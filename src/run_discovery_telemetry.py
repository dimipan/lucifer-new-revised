#!/usr/bin/env python3
"""One-command controlled, resumable Discovery rerun (unchanged layouts/seeds).

Default study: 40 run seeds (0..39) x 1000 episodes x three +D variants.
Uses original environment, cache, RNG seeding, max collection budget and
RL hyperparameters. The fair-prior patch prevents epsilon collapse for +Full+D.
The LLM prompt has NO X->Y->Z rule; only executed feedback enters memory.

    python run_discovery_telemetry.py --discovery-model llama3.1

Preflight / small pipeline test (not an LLM result):
    python run_discovery_telemetry.py --advisor simulated --runs 1 --episodes 10 \\
        --out telemetry_smoke

Optional memory ablation (separate output directory):
    python run_discovery_telemetry.py --memory-mode no-cross-episode \\
        --out discovery_nomemory_results
"""
from __future__ import annotations

import argparse
from run_grounding_sweep import trial_items
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

import run_grounding_sweep as sweep
from run_grounding_sweep_parallel import (
    _aggregate_per_config,
    _aggregate_variant,
    _first_threshold_endpoint,
    _install_fair_prior_patch,
    _run_summary,
    _validate_real_cache,
    _write_csv,
)

DEFAULT_VARIANTS = ("+D", "+G+D", "+G-full+D")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def checkpoint_name(root, variant, seed):
    slug = variant.replace("+", "plus")
    return root / "runs" / slug / f"seed_{seed:03d}.csv"


def save_checkpoint(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    _write_csv(tmp, rows)
    tmp.replace(path)


def read_checkpoint(path):
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    ints = ("run", "episode", "success", "collisions", "steps", "triggered",
            "explore_query_attempts", "explore_query_correct",
            "exploit_query_attempts", "exploit_query_correct",
            "all_collect_attempts", "all_collect_correct")
    for row in rows:
        for field in ints:
            if field in row:
                row[field] = int(row[field])
        if row["language_correct"] == "True":
            row["language_correct"] = True
        elif row["language_correct"] == "False":
            row["language_correct"] = False
        else:
            row["language_correct"] = None
    return rows


def acquisition_ett(rows, window=50, threshold=0.9):
    ordered = [dict(success=int(r["triggered"]), episode=int(r["episode"])) for r in rows]
    return _first_threshold_endpoint(ordered, len(ordered), window, threshold)


def extra_summary(rows, window=100, threshold=0.90):
    total = sum(int(r["all_collect_attempts"]) for r in rows)
    wrong = total - sum(int(r["all_collect_correct"]) for r in rows)
    acq = 100 * np.mean([int(r["triggered"]) for r in rows])
    given = [r for r in rows if int(r["triggered"])]
    conditional = (100 * np.mean([int(r["success"]) for r in given])
                   if given else float("nan"))
    acq_ett, hit = acquisition_ett(rows, window, threshold)
    return dict(acquisition_pct=float(acq), success_given_acquisition_pct=float(conditional),
                total_wrong_queries=int(wrong), total_query_attempts=int(total),
                acquisition90_ett=int(acq_ett), acquisition90_hit=int(hit))


def trace_summary(out, variant, seed):
    """Per-run advisor statistics from the saved decision trace (if any)."""
    path = out / "traces" / f"{variant.replace('+', 'plus')}_seed{seed:03d}.jsonl"
    empty = dict(advisor_calls=float("nan"), invalid_outputs=float("nan"),
                 nonstrict_outputs=float("nan"), advisor_errors=float("nan"),
                 avoidable_errors=float("nan"))
    if not path.exists():
        return empty
    decisions = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not decisions or "evidence_failed" not in decisions[0]:
        return empty
    errors = [d for d in decisions if d["executed"] and d["success"] is False]
    # Avoidable: the prompt already showed that this action fails here, or
    # showed another action that succeeds here.
    avoidable = [d for d in errors if d["recommendation"] in d["evidence_failed"]
                 or d["evidence_success"]]
    return dict(advisor_calls=len(decisions),
                invalid_outputs=sum(d["recommendation"] == "NONE" for d in decisions),
                nonstrict_outputs=sum((not d["strict_format"]) and d["recommendation"] != "NONE"
                                      for d in decisions),
                advisor_errors=len(errors),
                # Historical A already tells the answer; it does not have the
                # same feedback-evidence definition as B. Keep N/A, not 0.
                avoidable_errors=(float("nan") if decisions[0].get("prompt_mode") == "legacy"
                                  else len(avoidable)))


def aggregate_extra(per_run_extras):
    output = {}
    for metric in ("acquisition_pct", "success_given_acquisition_pct",
                   "total_wrong_queries", "total_query_attempts", "acquisition90_ett",
                   "advisor_calls", "invalid_outputs", "nonstrict_outputs",
                   "advisor_errors", "avoidable_errors"):
        vals = [float(r[metric]) for r in per_run_extras if math.isfinite(float(r[metric]))]
        output[metric] = round(float(np.mean(vals)), 3) if vals else float("nan")
        output[metric + "_std"] = round(float(np.std(vals)), 3) if vals else float("nan")
    output["acquisition90_hit_pct"] = round(100 * np.mean([
        r["acquisition90_hit"] for r in per_run_extras]), 1)
    # Conditional threshold time, as reported in the manuscript: mean over the
    # runs that reach the threshold (censored runs excluded, hit rate separate).
    hit = [float(r["acquisition90_ett"]) for r in per_run_extras if r["acquisition90_hit"]]
    output["acquisition90_ett_cond"] = round(float(np.mean(hit)), 3) if hit else float("nan")
    output["acquisition90_ett_cond_std"] = round(float(np.std(hit)), 3) if hit else float("nan")
    return output


def conditional_ett(run_summaries):
    hit = [float(s["ETT"]) for s in run_summaries if s["ETT_hit"]]
    return (dict(ETT_cond=round(float(np.mean(hit)), 3), ETT_cond_std=round(float(np.std(hit)), 3))
            if hit else dict(ETT_cond=float("nan"), ETT_cond_std=float("nan")))


def make_curves(variant, by_run, episodes, stride):
    curves = []
    for endpoint in range(stride, episodes + 1, stride):
        window = [r for run_rows in by_run.values() for r in run_rows
                  if endpoint - stride <= int(r["episode"]) < endpoint]
        if not window:
            continue
        attempts = sum(int(r["explore_query_attempts"]) for r in window)
        correct = sum(int(r["explore_query_correct"]) for r in window)
        curves.append(dict(
            variant=variant, episode_end=endpoint, n_episodes=len(window),
            mission_success_pct=round(100 * np.mean([int(r["success"]) for r in window]), 3),
            acquisition_pct=round(100 * np.mean([int(r["triggered"]) for r in window]), 3),
            exploration_query_accuracy_pct=(round(100 * correct / attempts, 3)
                                           if attempts else ""),
            exploratory_queries=attempts))
    return curves


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=int, default=40,
                    help="exact run IDs 0..runs-1 (default 40, identical to released runs)")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--variants", nargs="+", default=list(DEFAULT_VARIANTS),
                    help="Discovery configurations to rerun")
    ap.add_argument("--advisor", choices=("real", "rule", "simulated"), default="real",
                    help="real: LLM; rule: no-LLM elimination reference on the same feedback; "
                         "simulated: oracle smoke test")
    ap.add_argument("--items", choices=("fixed", "random"), default="fixed",
                    help="fixed: X,Y,Z every trial (original study); random: three distinct "
                         "letters of the 26 drawn per trial (seed), identical across conditions")
    ap.add_argument("--reference", action="store_true",
                    help="run the no-Discovery variants Baseline, +G-constraint, +G-full")
    ap.add_argument("--discovery-prompt", choices=("telemetry", "legacy", "protocol26"), default="telemetry",
                    help="legacy: the original protocol-aware prompt, rerun under the ordinary "
                         "epsilon schedule (corrects the published +Full+D row)")
    ap.add_argument("--prompt-style", choices=("ledger", "focused"), default="ledger",
                    help="telemetry prompt: ledger (16 Nov) or focused (evidence for the current point first)")
    ap.add_argument("--label-scheme", choices=("native", "permuted"), default="native",
                    help="permuted: per-seed permutation of the X/Y/Z labels shown to the advisor")
    ap.add_argument("--discovery-model", default="llama3.1")
    ap.add_argument("--memory-mode", choices=("memory", "no-cross-episode"), default="memory")
    ap.add_argument("--simulated-accuracy", type=float, default=1.0,
                    help="only for pipeline smoke; NOT a learning-from-feedback test")
    ap.add_argument("--info-budget", type=int, default=10)
    ap.add_argument("--collision-penalty", type=float, default=-20.0)
    ap.add_argument("--cache-path", default="grounding_cache.json")
    ap.add_argument("--out", default=None)
    ap.add_argument("--late-window", type=int, default=200)
    ap.add_argument("--ett-window", type=int, default=50)
    ap.add_argument("--ett-threshold", type=float, default=0.60)
    ap.add_argument("--curve-stride", type=int, default=50)
    ap.add_argument("--acquisition-window", type=int, default=100,
                    help="rolling episodes for acquisition threshold; paper default 100")
    ap.add_argument("--acquisition-threshold", type=float, default=0.90)
    ap.add_argument("--with-memory-ablation", action="store_true",
                    help="after full sweep, run memoryless +D control in same command")
    ap.add_argument("--force", action="store_true", help="overwrite completed checkpoints")
    ap.add_argument("--dry-run", action="store_true", help="validate configuration only")
    args = ap.parse_args()

    if args.runs <= 0 or args.episodes <= 0 or args.info_budget <= 0:
        ap.error("runs, episodes and info-budget must be positive")
    if args.ett_window < 1 or args.curve_stride < 1 or args.acquisition_window < 1:
        ap.error("ett-window, curve-stride, and acquisition-window must be positive")
    if not 0 <= args.acquisition_threshold <= 1:
        ap.error("acquisition-threshold must be in [0,1]")
    # Permit short smoke tests without manually overriding all windows.
    args.ett_window = min(args.ett_window, args.episodes)
    args.curve_stride = min(args.curve_stride, args.episodes)
    args.late_window = min(args.late_window, args.episodes)
    args.acquisition_window = min(args.acquisition_window, args.episodes)
    if args.with_memory_ablation and args.memory_mode != "memory":
        ap.error("--with-memory-ablation requires primary --memory-mode memory")
    if args.discovery_prompt == "legacy":
        if args.advisor != "real":
            ap.error("--discovery-prompt legacy requires --advisor real")
        if args.with_memory_ablation or args.memory_mode != "memory" or args.label_scheme != "native":
            ap.error("memory ablation and label permutation apply only to the telemetry prompt")
        if args.prompt_style != "ledger":
            ap.error("--prompt-style applies only to the telemetry prompt")
    telemetry = args.discovery_prompt in ("telemetry", "protocol26") and args.advisor in ("real", "rule")
    if not 0 <= args.ett_threshold <= 1:
        ap.error("ett-threshold must be between 0 and 1")
    if len(set(args.variants)) != len(args.variants):
        ap.error("duplicate variants supplied")
    if args.reference:
        if args.variants == list(DEFAULT_VARIANTS):
            args.variants = list(("Baseline", "+G-constraint", "+G-full"))
        if any(v not in ("Baseline", "+G-constraint", "+G-full") for v in args.variants):
            ap.error("--reference allows only: " + ", ".join(("Baseline", "+G-constraint", "+G-full")))
        if args.with_memory_ablation:
            ap.error("--reference has no advisor and no memory ablation")
        args.advisor = "simulated"   # never consulted: these variants have no Discovery
    elif any(v not in DEFAULT_VARIANTS for v in args.variants):
        ap.error("only Discovery variants are allowed: " + ", ".join(DEFAULT_VARIANTS))
    if args.discovery_prompt == "legacy" and args.items != "fixed":
        ap.error("the historical prompt names X, Y, Z; use --items fixed")

    root = Path(__file__).resolve().parent
    # Work from the project root to preserve relative path semantics in the
    # original environment, including its fixed grounding_cache.json path.
    import os
    os.chdir(root)
    if Path(args.cache_path).resolve() != (root / "grounding_cache.json").resolve():
        ap.error("the original environment hardcodes grounding_cache.json; use the existing cache")
    _validate_real_cache(args.cache_path, 1.0)

    default_out = ("discovery_legacy_ordinary_results" if args.discovery_prompt == "legacy"
                   else "discovery_protocol26_results" if args.discovery_prompt == "protocol26"
                   else "discovery_telemetry_results" if args.memory_mode == "memory"
                   else "discovery_nomemory_results")
    out = Path(args.out or default_out).resolve()
    manifest = {
        "purpose": ("historical three-label protocol reproduction" if args.discovery_prompt == "legacy"
                    else "given protocol, 26-action LLM choice set" if args.discovery_prompt == "protocol26"
                    else "unknown protocol, 26-action LLM choice set"),
        "advisor_action_pool": (3 if args.discovery_prompt == "legacy" else 26),
        "variants": args.variants, "seeds": list(range(args.runs)),
        "runs": args.runs, "episodes": args.episodes,
        "advisor": "none" if args.reference else args.advisor,
        "items": args.items,
        "trial_items": {str(s): "".join(trial_items(s, args.items)) for s in range(args.runs)},
        "discovery_model": ("none" if args.reference else args.discovery_model if args.advisor == "real"
                            else "elimination_rule" if args.advisor == "rule" else "simulated_smoke"),
        "memory_mode": args.memory_mode if telemetry else "not_applicable",
        "label_scheme": args.label_scheme if telemetry else "not_applicable",
        "prompt_style": args.prompt_style if telemetry else "not_applicable",
        "prompt_mode": ("reference" if args.reference else args.discovery_prompt if args.advisor == "real"
                        else "telemetry_rule" if args.advisor == "rule" else "simulated"),
        "info_budget": args.info_budget, "collision_penalty": args.collision_penalty,
        "discovery_accuracy": args.simulated_accuracy if args.advisor == "simulated" else None,
        "cache_sha256": sha(root / "grounding_cache.json"),
        "core_agent_sha256": sha(root / "hierarchical_agents.py"),
        "fair_patch_sha256": sha(root / "run_grounding_sweep_parallel.py"),
        "legacy_predictor_sha256": sha(root / "LLM_InformationPredictor.py"),
        "legacy_audit_sha256": sha(root / "audit_legacy_discovery.py"),
        "info_collection_sha256": sha(root / "InformationCollection.py"),
        "robot_utils_sha256": sha(root / "robot_utils.py"),
        "knowledge_base_sha256": sha(root / "sar_data_study.json"),
        "shaping_mechanisms_sha256": sha(root / "shaping_mechanisms.py"),
        "sweep_sha256": sha(root / "run_grounding_sweep.py"),
        "runner_sha256": sha(root / "run_discovery_telemetry.py"),
        "ett_window": args.ett_window, "ett_threshold": args.ett_threshold,
        "late_window": args.late_window, "curve_stride": args.curve_stride,
        "acquisition_window": args.acquisition_window,
        "acquisition_threshold": args.acquisition_threshold,
        "environment_sha256": sha(root / "environment_sar.py"),
        "layout_sha256": sha(root / "robot_utils.py"),
        "prompt_sha256": sha(root / "telemetry_discovery.py"),
        "fair_prior": True, "ordinary_epsilon_greedy": True,
    }
    print("Discovery rerun: " + ", ".join(args.variants))
    print(f"Seeds 0..{args.runs-1}; episodes={args.episodes}; budget={args.info_budget}")
    print(f"Model={manifest['discovery_model']} mode={manifest['prompt_mode']} memory={manifest['memory_mode']}")
    print("Existing 5x5 environment / 3 hazard configs / original seeds unchanged")
    print("Fair prior: ordinary epsilon-greedy; NO legacy exploitation switch")
    print(f"Validated nine-report cache: {manifest['cache_sha256'][:16]}...")
    print(f"Results: {out}")
    if args.dry_run:
        return

    if args.advisor == "real":
        # Fail before the first episode if the local LLM adapter is unavailable.
        try:
            from langchain_ollama import ChatOllama  # noqa F401
        except ImportError as exc:
            raise SystemExit("Install langchain-ollama and start Ollama on the run machine") from exc

    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        # The number of seeds may be extended in place (completed seeds are
        # reused); every other setting and source hash must match.
        strip = lambda m: {k: v for k, v in m.items() if k not in ("runs", "seeds")}
        previous = json.loads(manifest_path.read_text())
        # Safe extensions: add higher-numbered seeds, or add additional
        # variants to the same protocol without reusing data from other modes.
        original_variants = set(previous.get("variants", []))
        selected_variants = set(manifest["variants"])
        if not original_variants.issubset(selected_variants):
            raise SystemExit("Refusing to remove previously requested variants from a run directory")
        strip = lambda m: {k: v for k, v in m.items()
                           if k not in ("runs", "seeds", "variants")}
        if strip(previous) != strip(manifest):
            raise SystemExit(f"Settings/source differ from existing {manifest_path}; choose a fresh --out directory")
        if args.runs < int(previous.get("runs", 0)):
            raise SystemExit("Refusing to shrink seed count in an existing run folder; use a new --out")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")

    _install_fair_prior_patch(args.episodes)
    ns = argparse.Namespace(
        episodes=args.episodes, info_budget=args.info_budget,
        collision_penalty=args.collision_penalty,
        language_accuracy=1.0, simulated_grounding=False,
        real_discovery=(args.advisor in ("real", "rule")),
        discovery_model=args.discovery_model, discovery_accuracy=args.simulated_accuracy,
        discovery_prompt=args.discovery_prompt, memory_mode=args.memory_mode,
        label_scheme=args.label_scheme, prompt_style=args.prompt_style, items=args.items,
        telemetry_advisor=("rule" if args.advisor == "rule" else "llm"),
        trace_dir=str(out / "traces"),
    )
    all_by_variant = defaultdict(dict)
    for variant in args.variants:
        for seed in range(args.runs):
            checkpoint = checkpoint_name(out, variant, seed)
            if checkpoint.exists() and not args.force:
                try:
                    rows = read_checkpoint(checkpoint)
                    if (len(rows) != args.episodes or
                            [int(r["episode"]) for r in rows] != list(range(args.episodes)) or
                            any(int(r["run"]) != seed for r in rows) or
                            any(r["variant"] != variant for r in rows)):
                        raise ValueError("checkpoint episode/seed/variant mismatch")
                    if args.advisor in ("real", "rule") and not (
                            out / "traces" / f"{variant.replace('+', 'plus')}_seed{seed:03d}.jsonl").exists():
                        raise ValueError("matching telemetry decision trace missing")
                except (ValueError, KeyError, OSError) as exc:
                    raise SystemExit(f"Checkpoint requires inspection: {checkpoint}: {exc} "
                                     "(rerun with --force to regenerate all selected seeds)") from exc
                print(f"[resume] {variant} seed {seed}", flush=True)
            else:
                print(f"[run]    {variant} seed {seed}", flush=True)
                rows, grounding_calls, discovery_times = sweep.run_one(variant, seed, ns)
                if grounding_calls:
                    raise RuntimeError("Warm grounding cache unexpectedly performed live grounding calls")
                if len(rows) != args.episodes:
                    raise RuntimeError(f"Expected {args.episodes} episode rows, got {len(rows)}")
                save_checkpoint(checkpoint, rows)
                print(f"         MSR={100*np.mean([r['success'] for r in rows]):.2f}% "
                      f"acquisition={100*np.mean([r['triggered'] for r in rows]):.2f}% "
                      f"D_calls={len(discovery_times)}", flush=True)
            all_by_variant[variant][seed] = rows

    aggregates, per_run_rows, per_config_rows, episode_rows, curves = [], [], [], [], []
    for variant in args.variants:
        run_summaries, extras = [], []
        for seed, rows in sorted(all_by_variant[variant].items()):
            summary = _run_summary(variant, rows, args.episodes,
                                   args.late_window, args.ett_window, args.ett_threshold)
            more = extra_summary(rows, window=args.acquisition_window,
                                 threshold=args.acquisition_threshold)
            more.update(trace_summary(out, variant, seed))
            summary.update(more)
            run_summaries.append(summary)
            per_run_rows.append(summary)
            extras.append(more)
            episode_rows.extend(rows)
        item = _aggregate_variant(variant, run_summaries)
        item.update(aggregate_extra(extras))
        item.update(conditional_ett(run_summaries))
        aggregates.append(item)
        per_config_rows.extend(_aggregate_per_config(
            variant, all_by_variant[variant], args.episodes, args.late_window))
        curves.extend(make_curves(variant, all_by_variant[variant], args.episodes, args.curve_stride))

    # Flatten decision traces for BOTH historical and feedback-only conditions.
    # The historical prompt is unchanged; its wrapper records actual outcomes.
    decision_rows, map_rows = [], []
    has_decision_trace = args.advisor in ("real", "rule")
    if has_decision_trace:
        for variant in args.variants:
            for seed in range(args.runs):
                trace = out / "traces" / f"{variant.replace('+', 'plus')}_seed{seed:03d}.jsonl"
                decisions = [json.loads(line) for line in trace.read_text().splitlines() if line.strip()]
                if decisions:
                    first = decisions[0]
                    if first.get("trial_seed") != seed or first.get("decision_number") != 1:
                        raise RuntimeError(f"Trial-seed isolation check failed: {trace}")
                    mapping = first.get("permutation", {})
                    map_rows.append(dict(variant=variant, seed=seed,
                                         real_X_shown=mapping.get("X"),
                                         real_Y_shown=mapping.get("Y"),
                                         real_Z_shown=mapping.get("Z"),
                                         calls=len(decisions)))
                else:
                    # A seed may never reach a collection decision in a short
                    # pilot. Record its mapping anyway: it was an independent
                    # trial and still belongs in the denominator.
                    from telemetry_discovery import TelemetryInformationPredictor
                    advisor = TelemetryInformationPredictor(
                        llm=object(), label_scheme=args.label_scheme, seed=seed)
                    mapping = advisor.permutation
                    map_rows.append(dict(variant=variant, seed=seed,
                                         real_X_shown=mapping.get("X"),
                                         real_Y_shown=mapping.get("Y"),
                                         real_Z_shown=mapping.get("Z"), calls=0))
                for d in decisions:
                    decision_rows.append(dict(
                        variant=variant, seed=seed, episode=d.get("episode"),
                        decision_number=d.get("decision_number"),
                        stage=d.get("collected_before"), row=d.get("row"), col=d.get("col"),
                        recommendation=d.get("recommendation"),
                        shown_recommendation=d.get("shown_recommendation"),
                        executed=d.get("executed"), success=d.get("success"),
                        correct_after_execution=(int(d["success"]) if d.get("success") is not None
                                                 and d.get("executed") else ""),
                        invalid=int(d.get("recommendation") == "NONE"),
                        nonstrict=int(not d.get("strict_format", False)),
                        memory_observations=d.get("memory_observations"),
                        previously_seen_success=int(bool(d.get("evidence_success"))),
                        repeated_known_failure=int(d.get("recommendation") in d.get("evidence_failed", [])),
                        duration_s=d.get("duration_s"),
                        prompt_sha256=d.get("prompt_sha256")))
    if has_decision_trace:
        _write_csv(out / "advisor_decisions.csv", decision_rows)
        _write_csv(out / "seed_label_maps.csv", map_rows)
        by_period = defaultdict(list)
        for d in decision_rows:
            end = ((int(d["episode"]) // args.curve_stride) + 1) * args.curve_stride
            by_period[(d["variant"], end)].append(d)
        advisor_curves = []
        for (variant, end), batch in sorted(by_period.items()):
            executed = [d for d in batch if d["executed"]]
            succeeded = sum(d["correct_after_execution"] == 1 for d in executed)
            advisor_curves.append(dict(
                variant=variant, episode_end=end, advisor_calls=len(batch),
                executed_advisor_calls=len(executed),
                successful_advisor_calls=succeeded,
                conservative_advisor_accuracy_pct=round(100*succeeded/len(batch), 3),
                executed_advisor_accuracy_pct=(round(100*succeeded/len(executed), 3)
                                               if executed else ""),
                invalid_outputs=sum(d["invalid"] for d in batch),
                mean_prompt_memory_observations=(round(float(np.mean([float(d["memory_observations"])
                    for d in batch if d["memory_observations"] is not None])), 3)
                    if any(d["memory_observations"] is not None for d in batch) else "")
            ))
        _write_csv(out / "advisor_learning_curves.csv", advisor_curves)
    _write_csv(out / "sweep_summary.csv", aggregates)
    _write_csv(out / "sweep_run_metrics.csv", per_run_rows)
    _write_csv(out / "sweep_episodes.csv", episode_rows)
    _write_csv(out / "sweep_per_config.csv", per_config_rows)
    _write_csv(out / "learning_curves.csv", curves)
    _write_csv(out / "table_candidates.csv", [
        {key: row[key] for key in (
            "variant", "n_runs", "MSR", "MSR_std", "MSR_late", "MSR_late_std",
            "SMS", "SMS_std", "HCR", "HCR_std", "ETT_cond", "ETT_cond_std", "ETT_hit_pct",
            "ETT", "ETT_std", "EQA", "EQA_std", "OCA", "OCA_std", "acquisition_pct",
            "success_given_acquisition_pct", "total_wrong_queries",
            "acquisition90_ett_cond", "acquisition90_hit_pct",
            "advisor_calls", "invalid_outputs", "nonstrict_outputs",
            "advisor_errors", "avoidable_errors"
        )} for row in aggregates
    ])
    print("\nCONTROLLED +D TABLE CANDIDATES (per-run mean +/- SD):")
    for row in aggregates:
        print(f"{row['variant']:12s} MSR={row['MSR']:.2f}±{row['MSR_std']:.2f} "
              f"SMS={row['SMS']:.2f}±{row['SMS_std']:.2f} "
              f"EQA={row['EQA']:.2f}±{row['EQA_std']:.2f} "
              f"acq={row['acquisition_pct']:.2f} "
              f"wrong queries/run={row['total_wrong_queries']:.1f} "
              f"ETT(cond)={row['ETT_cond']:.1f} [{row['ETT_hit_pct']:.0f}% of runs] "
              f"advisor errors/run={row['advisor_errors']:.1f} "
              f"(avoidable {row['avoidable_errors']:.1f}, invalid {row['invalid_outputs']:.1f})")
    print(f"\nSaved table_candidates.csv, run/episode/per-config statistics, curves and raw advisor traces under {out}")
    if args.advisor == "simulated":
        print("WARNING: simulated smoke results are NOT evidence for LLM memory-guided Discovery")

    if args.with_memory_ablation:
        if args.advisor not in ("real", "rule"):
            raise SystemExit("The memory ablation requires --advisor real or rule")
        import subprocess
        import sys
        control_dir = out.parent / (out.name + "_no_cross_episode")
        cmd = [sys.executable, str(root / "run_discovery_telemetry.py"),
               "--runs", str(args.runs), "--episodes", str(args.episodes),
               "--variants", "+D", "--advisor", args.advisor, "--memory-mode", "no-cross-episode",
               "--label-scheme", args.label_scheme, "--prompt-style", args.prompt_style,
               "--items", args.items,
               "--discovery-prompt", args.discovery_prompt,
               "--discovery-model", args.discovery_model, "--info-budget", str(args.info_budget),
               "--collision-penalty", str(args.collision_penalty),
               "--ett-window", str(args.ett_window), "--ett-threshold", str(args.ett_threshold),
               "--late-window", str(args.late_window), "--curve-stride", str(args.curve_stride),
               "--acquisition-window", str(args.acquisition_window),
               "--acquisition-threshold", str(args.acquisition_threshold),
               "--out", str(control_dir)]
        if args.force:
            cmd.append("--force")
        print("\nRunning no-cross-episode-memory +D control in the same command.", flush=True)
        subprocess.run(cmd, check=True)
        with (control_dir / "sweep_summary.csv").open(newline="") as f:
            control = next(csv.DictReader(f))
        standard = next(x for x in aggregates if x["variant"] == "+D") if "+D" in args.variants else None
        if standard:
            comparison = []
            for metric in ("EQA", "OCA", "MSR", "SMS", "acquisition_pct", "total_wrong_queries",
                           "advisor_errors", "avoidable_errors"):
                comparison.append(dict(
                    metric=metric,
                    memory_mean=standard[metric], memory_std=standard.get(metric + "_std"),
                    no_cross_episode_mean=control[metric], no_cross_episode_std=control.get(metric + "_std"),
                    memory_minus_control=round(float(standard[metric]) - float(control[metric]), 3)
                ))
            _write_csv(out / "memory_ablation_comparison.csv", comparison)
            print("Memory ablation comparison saved: " + str(out / "memory_ablation_comparison.csv"))


if __name__ == "__main__":
    main()
