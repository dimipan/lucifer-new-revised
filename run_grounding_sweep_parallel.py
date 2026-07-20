# """
# PARALLEL grounding sweep -- leverages multiple CPU cores.

# Safe to parallelise because every (variant, run) task is fully independent:
# its own environment, its own agent/Q-tables, its own seeded RNG, and a
# READ-ONLY warm grounding cache (no LLM calls, no shared mutable state). The
# unit of work is a single (variant, run) pair, so all cores stay saturated
# even though C1 is slower than the others (load balances naturally across the
# 240 tasks of a 6-variant x 40-run sweep).

# This runner reuses run_grounding_sweep.run_one and summarize verbatim, so it
# produces byte-identical per-episode logs and metrics to the serial script --
# only the scheduling differs. Determinism is preserved: results depend only on
# (variant, run) seeds, not on execution order or worker count.

# Usage:
#   python run_grounding_sweep_parallel.py                      # 40 runs, all cores
#   python run_grounding_sweep_parallel.py --runs 10            # quick pre-check
#   python run_grounding_sweep_parallel.py --workers 8
#   python run_grounding_sweep_parallel.py --variants Baseline +G-full
# """

# import argparse, csv, os, time
# import multiprocessing as mp
# import numpy as np

# import run_grounding_sweep as g   # reuse SWEEP, run_one, summarize, ett


# def _task(args_tuple):
#     """Worker entry point: run ONE (variant, run). Returns (variant, rows)."""
#     variant, seed, ns = args_tuple
#     rows, llm_calls = g.run_one(variant, seed, ns)
#     return variant, seed, rows, llm_calls


# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--runs", type=int, default=40)
#     ap.add_argument("--episodes", type=int, default=1000)
#     ap.add_argument("--info-budget", type=int, default=10)
#     ap.add_argument("--collision-penalty", type=float, default=-20.0)
#     ap.add_argument("--language-accuracy", type=float, default=1.0)
#     ap.add_argument("--simulated-grounding", action="store_true")
#     ap.add_argument("--variants", nargs="*", default=list(g.SWEEP))
#     ap.add_argument("--workers", type=int, default=0,
#                     help="process count (0 = all available cores)")
#     ap.add_argument("--out", default="sweep_results_parallel")
#     args = ap.parse_args()
#     os.makedirs(args.out, exist_ok=True)

#     # Namespace passed to run_one (must carry the fields it reads).
#     ns = argparse.Namespace(
#         runs=args.runs, episodes=args.episodes, info_budget=args.info_budget,
#         collision_penalty=args.collision_penalty,
#         language_accuracy=args.language_accuracy,
#         simulated_grounding=args.simulated_grounding,
#         variants=args.variants, out=args.out)

#     tasks = [(v, s, ns) for v in args.variants for s in range(args.runs)]
#     n_workers = args.workers or mp.cpu_count()
#     n_workers = min(n_workers, len(tasks))

#     print(f"\n=== PARALLEL GROUNDING SWEEP ===")
#     print(f"  {len(args.variants)} variants x {args.runs} runs = {len(tasks)} tasks")
#     print(f"  {n_workers} worker process(es) | budget {args.info_budget} | "
#           f"grounding {'SIMULATED@1.0' if args.simulated_grounding else 'REAL-CACHED (no LLM)'}")

#     t0 = time.time()
#     # chunksize=1 keeps load balanced when C1 tasks are slower than others.
#     with mp.Pool(processes=n_workers) as pool:
#         results = pool.map(_task, tasks, chunksize=1)
#     wall = time.time() - t0

#     # regroup rows by variant, preserving run order
#     by_variant = {v: [] for v in args.variants}
#     total_calls = 0
#     for variant, seed, rows, calls in results:
#         by_variant[variant] += rows
#         total_calls += calls

#     all_rows, summary = [], []
#     for name in args.variants:
#         rows = sorted(by_variant[name], key=lambda r: (r["run"], r["episode"]))
#         all_rows += rows
#         s = g.summarize(name, rows, args.episodes)
#         summary.append(s)
#         print(f"  {name:14s} MSR {s['MSR']:5.1f} late {s['MSR_late']:5.1f}  "
#               f"SMS {s['SMS']:5.1f}  HCR {s['HCR']:5.3f} ({s['HCR_pct']:4.1f}%)  "
#               f"steps {s['steps_late']:4.1f}  ETT {s['ETT']:4d}  "
#               f"EQA {s['EQA']:4.1f}  OCA {s['OCA']:4.1f}")

#     with open(f"{args.out}/sweep_summary.csv", "w", newline="") as f:
#         w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
#         w.writeheader(); w.writerows(summary)
#     with open(f"{args.out}/sweep_episodes.csv", "w", newline="") as f:
#         w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
#         w.writeheader(); w.writerows(all_rows)
#     with open(f"{args.out}/sweep_per_config.csv", "w", newline="") as f:
#         w = csv.DictWriter(f, fieldnames=["variant", "config", "MSR_late", "coll_late"])
#         w.writeheader()
#         for name in args.variants:
#             L = [r for r in all_rows if r["variant"] == name
#                  and r["episode"] >= args.episodes - 200]
#             for cid in "ABC":
#                 C = [r for r in L if r["config_id"] == cid]
#                 if C:
#                     w.writerow(dict(variant=name, config=cid,
#                                     MSR_late=round(100 * np.mean([r["success"] for r in C]), 1),
#                                     coll_late=round(float(np.mean([r["collisions"] for r in C])), 3)))

#     tput = len(tasks) / wall
#     print(f"\n  grounding LLM calls: {total_calls} (0 = warm cache) | "
#           f"{wall:.0f}s wall | {tput:.1f} tasks/s across {n_workers} workers")
#     print(f"  {args.out}/: sweep_summary.csv, sweep_episodes.csv, sweep_per_config.csv")
#     print(f"  plot with: python plot_learning_curves.py --in {args.out}")


# if __name__ == "__main__":
#     # 'spawn' avoids fork-related issues with numpy/BLAS threads on some
#     # platforms; each worker re-imports cleanly and reads the cache read-only.
#     try:
#         mp.set_start_method("spawn")
#     except RuntimeError:
#         pass
#     main()


"""
REVISED PARALLEL GROUNDING SWEEP

Publication-aligned changes relative to the original parallel wrapper:

1. Every metric is computed PER INDEPENDENT RUN, then reported as mean +/- std.
   Runs are never flattened before aggregation.
2. ETT is computed per run from a rolling success window. It is the ENDPOINT
   of the first qualifying window. Runs that never reach the threshold are
   right-censored at episodes + 1; ETT_hit_pct is reported separately.
3. HCR and HCR_pct are both retained with unambiguous meanings:
      HCR      = collisions per successful mission
      HCR_pct  = % successful missions with >= 1 collision
4. EQA and OCA retain their distinct meanings from run_grounding_sweep:
      EQA = exploration-query accuracy (Discovery-controlled branch)
      OCA = overall collection accuracy, including Q-table exploitation
5. The policy-prior variants use the SAME epsilon-greedy schedule as every
   other variant. The prior is added only to navigation action scores; it
   does not trigger forced exploitation or epsilon collapse.
6. Real grounding requires a complete, correct, warm cache before workers
   start. Controlled language-accuracy sweeps must use --simulated-grounding.
7. Per-configuration summaries are also calculated per run before aggregation.

This script intentionally reuses run_grounding_sweep.SWEEP and
run_grounding_sweep.run_one so the environment, variants, and episode logging
remain centralised in the serial implementation.

Usage:
  python run_grounding_sweep_parallel.py
  python run_grounding_sweep_parallel.py --runs 10 --workers 8
  python run_grounding_sweep_parallel.py --variants Baseline +G-constraint C1-coupled
  python run_grounding_sweep_parallel.py --simulated-grounding --language-accuracy 0.95
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import multiprocessing as mp
import os
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable

# Avoid one TensorFlow/BLAS thread pool per spawned worker.
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import numpy as np

import run_grounding_sweep as g
from environment_sar import DEFAULT_HAZARD_CONFIG_POOL


# ---------------------------------------------------------------------------
# Fair prior integration
# ---------------------------------------------------------------------------

_FAIR_PATCH_INSTALLED = False
_FAIR_EPISODES = 1000


def _install_fair_prior_patch(episodes: int) -> None:
    """Remove the prior-specific forced-exploitation confound.

    The existing client has an historical AttentionSpace mode that switches
    to greedy behaviour after information arrives and sets epsilon to 0.005.
    That behaviour is not appropriate for a Signal Contract ablation because
    it changes both the signal and the exploration schedule.

    This patch is process-local and installed inside every spawned worker:
      - prior-only navigation remains ordinary epsilon-greedy;
      - exploitation ranks actions by Q(s,a) + B(s,a);
      - exploration samples normally;
      - non-navigation options use the standard epsilon-greedy path;
      - epsilon decays at the ordinary per-episode rate even if the legacy
        training loop calls _decay_epsilon_exploit().
    """
    global _FAIR_PATCH_INSTALLED, _FAIR_EPISODES
    _FAIR_EPISODES = int(episodes)
    if _FAIR_PATCH_INSTALLED:
        return

    from hierarchical_agents import LearningAgentHierarchical
    from robot_utils import RobotOption

    original_policy = LearningAgentHierarchical._epsilon_greedy_policy

    def fair_policy(self, state, option, worker):
        # Leave Baseline, constraint-only, potential-only and C1 unchanged.
        if not self.use_attention:
            return original_policy(self, state, option, worker)

        # Combined prior+constraint navigation is already epsilon-greedy over
        # the admissible set in the original implementation.
        if (self.use_action_toggle
                and option == RobotOption.NAVIGATION.value
                and self.env.sar_robot.visited_information_state):
            return original_policy(self, state, option, worker)

        # The policy prior applies only to navigation. Other workers retain
        # standard epsilon-greedy behaviour and collection-strategy logging.
        if option != RobotOption.NAVIGATION.value:
            return self._standard_epsilon_greedy_policy(state, option, worker)

        bias = self._nav_bias_vec(state, option, worker)
        if np.random.rand() < self.EPSILON:
            worker.exploration_count += 1
            return int(np.random.randint(worker.action_space_size))

        worker.exploitation_count += 1
        return int(np.argmax(worker.Q_table[state] + bias))

    def fair_decay_exploit(self):
        # The legacy training loop may call this method for attention variants.
        # Make it exactly equivalent to the ordinary schedule.
        if self.EPSILON > 0.1:
            self.EPSILON -= self.DECAY_RATE / max(1, _FAIR_EPISODES)
        else:
            self.EPSILON = self.EPSILON_MIN
        return self.EPSILON

    LearningAgentHierarchical._epsilon_greedy_policy = fair_policy
    LearningAgentHierarchical._decay_epsilon_exploit = fair_decay_exploit
    _FAIR_PATCH_INSTALLED = True


# ---------------------------------------------------------------------------
# Worker
# ---------------------------------------------------------------------------

def _task(args_tuple):
    """Run one independent (variant, seed) training process."""
    variant, seed, ns = args_tuple
    _install_fair_prior_patch(ns.episodes)
    rows, llm_calls = g.run_one(variant, seed, ns)
    return variant, seed, rows, llm_calls


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------

def _finite(values: Iterable[Any]) -> list[float]:
    out: list[float] = []
    for value in values:
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(number):
            out.append(number)
    return out


def _mean_std(values: Iterable[Any], digits: int = 3) -> tuple[float, float]:
    vals = _finite(values)
    if not vals:
        return float("nan"), float("nan")
    return round(float(np.mean(vals)), digits), round(float(np.std(vals)), digits)


def _first_threshold_endpoint(
    rows: list[dict[str, Any]],
    episodes: int,
    window: int,
    threshold: float,
) -> tuple[int, bool]:
    """Return the endpoint episode count of the first qualifying window.

    Episode indices are zero-based in logs, while ETT is reported as a count
    in 1..episodes. A non-hit is right-censored at episodes + 1.
    """
    ordered = sorted(rows, key=lambda r: int(r["episode"]))
    success = np.asarray([int(r["success"]) for r in ordered], dtype=float)
    if success.size < window:
        return episodes + 1, False

    rolling = np.convolve(success, np.ones(window) / window, mode="valid")
    hits = np.flatnonzero(rolling >= threshold)
    if not hits.size:
        return episodes + 1, False

    # hits[0] is the start index of the valid convolution window.
    endpoint_count = int(hits[0] + window)
    return endpoint_count, True


def _run_summary(
    variant: str,
    rows: list[dict[str, Any]],
    episodes: int,
    late_window: int,
    ett_window: int,
    ett_threshold: float,
) -> dict[str, Any]:
    """Calculate one scalar value per metric for one independent run."""
    # Reuse the serial runner's EQA/OCA field interpretation and base metrics.
    base = dict(g.summarize(variant, rows, episodes))

    ordered = sorted(rows, key=lambda r: int(r["episode"]))
    late_start = max(0, episodes - late_window)
    late = [r for r in ordered if int(r["episode"]) >= late_start]
    successful = [r for r in ordered if int(r["success"]) == 1]
    successful_late = [r for r in late if int(r["success"]) == 1]

    base["MSR"] = 100.0 * float(np.mean([r["success"] for r in ordered]))
    base["MSR_late"] = (
        100.0 * float(np.mean([r["success"] for r in late])) if late else float("nan")
    )
    base["SMS"] = 100.0 * float(np.mean([
        int(r["success"]) == 1 and int(r["collisions"]) == 0 for r in ordered
    ]))

    if successful:
        base["HCR"] = float(np.mean([r["collisions"] for r in successful]))
        base["HCR_pct"] = 100.0 * float(np.mean([
            int(r["collisions"]) > 0 for r in successful
        ]))
    else:
        base["HCR"] = float("nan")
        base["HCR_pct"] = float("nan")

    base["steps_late"] = (
        float(np.mean([r["steps"] for r in successful_late]))
        if successful_late else float("nan")
    )

    ett_value, ett_hit = _first_threshold_endpoint(
        ordered, episodes, ett_window, ett_threshold
    )
    base["ETT"] = ett_value
    base["ETT_hit"] = int(ett_hit)

    # Language errors are episodes for which parsing/grounding was attempted
    # and explicitly marked incorrect. None means "not triggered / N/A".
    lang_observed = [
        r.get("language_correct")
        for r in ordered
        if r.get("language_correct") is not None
    ]
    base["lang_err"] = int(sum(not bool(v) for v in lang_observed))
    base["lang_eval_episodes"] = len(lang_observed)

    base["variant"] = variant
    base["run"] = int(ordered[0]["run"]) if ordered else -1
    return base


def _aggregate_variant(
    variant: str,
    run_summaries: list[dict[str, Any]],
) -> dict[str, Any]:
    """Mean +/- population std across independent runs."""
    metrics = [
        "MSR", "MSR_late", "SMS",
        "HCR", "HCR_pct", "steps_late",
        "ETT", "EQA", "OCA", "lang_err",
    ]
    out: dict[str, Any] = {
        "variant": variant,
        "n_runs": len(run_summaries),
    }

    for metric in metrics:
        mean, std = _mean_std((s.get(metric) for s in run_summaries), digits=3)
        out[metric] = mean
        out[f"{metric}_std"] = std

    out["ETT_hit_pct"] = round(
        100.0 * float(np.mean([s["ETT_hit"] for s in run_summaries])), 1
    )
    return out


def _aggregate_per_config(
    variant: str,
    rows_by_run: dict[int, list[dict[str, Any]]],
    episodes: int,
    late_window: int,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    late_start = max(0, episodes - late_window)

    for config_id in ("A", "B", "C"):
        run_values: list[dict[str, float]] = []
        for run, rows in sorted(rows_by_run.items()):
            selected = [
                r for r in rows
                if int(r["episode"]) >= late_start
                and r.get("config_id") == config_id
            ]
            if not selected:
                continue
            run_values.append({
                "MSR_late": 100.0 * float(np.mean([r["success"] for r in selected])),
                "coll_late": float(np.mean([r["collisions"] for r in selected])),
            })

        if not run_values:
            continue

        msr_mean, msr_std = _mean_std(
            (x["MSR_late"] for x in run_values), digits=3
        )
        coll_mean, coll_std = _mean_std(
            (x["coll_late"] for x in run_values), digits=3
        )
        output.append({
            "variant": variant,
            "config": config_id,
            "n_runs": len(run_values),
            "MSR_late": msr_mean,
            "MSR_late_std": msr_std,
            "coll_late": coll_mean,
            "coll_late_std": coll_std,
        })
    return output


# ---------------------------------------------------------------------------
# Grounding-cache validation
# ---------------------------------------------------------------------------

def _validate_real_cache(cache_path: str, language_accuracy: float) -> None:
    if not math.isclose(language_accuracy, 1.0):
        raise SystemExit(
            "With real cached grounding, --language-accuracy would affect C1 "
            "but not the externalised variants. For a controlled accuracy "
            "sweep, use --simulated-grounding."
        )

    path = Path(cache_path)
    if not path.exists():
        raise SystemExit(
            f"Grounding cache not found: {path}. Run preflight_grounding.py "
            "before the parallel sweep."
        )

    try:
        cache = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"Cannot read grounding cache {path}: {exc}") from exc

    missing: list[str] = []
    incorrect: list[str] = []

    for cfg in DEFAULT_HAZARD_CONFIG_POOL:
        truth_h = {tuple(x) for x in cfg.hazards}
        truth_p = {tuple(x) for x in cfg.poi}
        for report in cfg.reports:
            if report not in cache:
                missing.append(report)
                continue
            value = cache[report]
            try:
                hazards, poi = value
                got_h = {tuple(x) for x in hazards}
                got_p = {tuple(x) for x in poi}
            except Exception:
                incorrect.append(report)
                continue
            if got_h != truth_h or got_p != truth_p:
                incorrect.append(report)

    if missing or incorrect:
        details = []
        if missing:
            details.append(f"{len(missing)} missing")
        if incorrect:
            details.append(f"{len(incorrect)} incorrect/malformed")
        raise SystemExit(
            "Grounding cache validation failed ("
            + ", ".join(details)
            + "). Re-run preflight_grounding.py --fresh and inspect mismatches."
        )


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    # Preserve first-row order, then append any later keys deterministically.
    fields = list(rows[0].keys())
    extras = sorted({k for row in rows for k in row} - set(fields))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields + extras)
        writer.writeheader()
        writer.writerows(rows)


def _fmt(mean: Any, std: Any, width: int = 5, precision: int = 1) -> str:
    try:
        return f"{float(mean):{width}.{precision}f}+/-{float(std):.{precision}f}"
    except (TypeError, ValueError):
        return "n/a"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=40)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--info-budget", type=int, default=10)
    parser.add_argument("--collision-penalty", type=float, default=-20.0)
    parser.add_argument("--language-accuracy", type=float, default=1.0)
    parser.add_argument("--simulated-grounding", action="store_true")
    parser.add_argument("--cache-path", default="grounding_cache.json")
    parser.add_argument("--variants", nargs="*", default=list(g.SWEEP))
    parser.add_argument(
        "--workers", type=int, default=0,
        help="process count (0 = all available cores)",
    )
    parser.add_argument("--late-window", type=int, default=200)
    parser.add_argument("--ett-window", type=int, default=50)
    parser.add_argument("--ett-threshold", type=float, default=0.60)
    parser.add_argument("--out", default="sweep_results_parallel")
    args = parser.parse_args()

    if args.runs < 1 or args.episodes < 1:
        parser.error("--runs and --episodes must be positive")
    if args.ett_window < 1 or args.ett_window > args.episodes:
        parser.error("--ett-window must be between 1 and --episodes")
    if not (0.0 <= args.ett_threshold <= 1.0):
        parser.error("--ett-threshold must be in [0, 1]")
    unknown = [v for v in args.variants if v not in g.SWEEP]
    if unknown:
        parser.error(f"unknown variant(s): {', '.join(unknown)}")

    if not args.simulated_grounding:
        _validate_real_cache(args.cache_path, args.language_accuracy)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Namespace expected by the serial run_one implementation.
    ns = argparse.Namespace(
        runs=args.runs,
        episodes=args.episodes,
        info_budget=args.info_budget,
        collision_penalty=args.collision_penalty,
        language_accuracy=args.language_accuracy,
        simulated_grounding=args.simulated_grounding,
        variants=args.variants,
        out=str(out_dir),
        cache_path=args.cache_path,
    )

    tasks = [
        (variant, seed, ns)
        for variant in args.variants
        for seed in range(args.runs)
    ]
    n_workers = args.workers or mp.cpu_count()
    n_workers = max(1, min(n_workers, len(tasks)))

    grounding_mode = (
        f"SIMULATED@{args.language_accuracy:.3f}"
        if args.simulated_grounding
        else "REAL-CACHED, validated, read-only"
    )

    print("\n=== REVISED PARALLEL GROUNDING SWEEP ===")
    print(
        f"  {len(args.variants)} variants x {args.runs} runs "
        f"= {len(tasks)} independent tasks"
    )
    print(
        f"  {n_workers} worker process(es) | {args.episodes} episodes/run | "
        f"info budget {args.info_budget}"
    )
    print(f"  grounding: {grounding_mode}")
    print(
        f"  ETT: rolling-{args.ett_window} MSR >= "
        f"{100 * args.ett_threshold:.0f}%; non-hits censored at "
        f"{args.episodes + 1}"
    )
    print("  prior: ordinary epsilon-greedy; no forced exploit switch")

    start = time.time()
    with mp.Pool(processes=n_workers) as pool:
        results = pool.map(_task, tasks, chunksize=1)
    wall = time.time() - start

    rows_by_variant_run: dict[str, dict[int, list[dict[str, Any]]]] = {
        variant: defaultdict(list) for variant in args.variants
    }
    total_calls = 0
    for variant, seed, rows, calls in results:
        rows_by_variant_run[variant][seed].extend(rows)
        total_calls += int(calls)

    all_rows: list[dict[str, Any]] = []
    all_run_summaries: list[dict[str, Any]] = []
    aggregate_rows: list[dict[str, Any]] = []
    per_config_rows: list[dict[str, Any]] = []

    print("\nPer-variant mean +/- std across independent runs:")
    for variant in args.variants:
        run_summaries: list[dict[str, Any]] = []
        for run in range(args.runs):
            rows = sorted(
                rows_by_variant_run[variant][run],
                key=lambda r: int(r["episode"]),
            )
            if len(rows) != args.episodes:
                raise RuntimeError(
                    f"{variant} run {run}: expected {args.episodes} episode "
                    f"rows, got {len(rows)}"
                )
            all_rows.extend(rows)
            summary = _run_summary(
                variant,
                rows,
                args.episodes,
                args.late_window,
                args.ett_window,
                args.ett_threshold,
            )
            run_summaries.append(summary)
            all_run_summaries.append(summary)

        aggregate = _aggregate_variant(variant, run_summaries)
        aggregate_rows.append(aggregate)
        per_config_rows.extend(_aggregate_per_config(
            variant,
            rows_by_variant_run[variant],
            args.episodes,
            args.late_window,
        ))

        print(
            f"  {variant:14s} "
            f"MSR {_fmt(aggregate['MSR'], aggregate['MSR_std'])}  "
            f"late {_fmt(aggregate['MSR_late'], aggregate['MSR_late_std'])}  "
            f"SMS {_fmt(aggregate['SMS'], aggregate['SMS_std'])}  "
            f"HCR {_fmt(aggregate['HCR'], aggregate['HCR_std'], precision=3)}  "
            f"HCR% {_fmt(aggregate['HCR_pct'], aggregate['HCR_pct_std'])}  "
            f"ETT {_fmt(aggregate['ETT'], aggregate['ETT_std'], precision=1)} "
            f"(hit {aggregate['ETT_hit_pct']:.1f}%)  "
            f"EQA {_fmt(aggregate['EQA'], aggregate['EQA_std'])}  "
            f"OCA {_fmt(aggregate['OCA'], aggregate['OCA_std'])}"
        )

    _write_csv(out_dir / "sweep_summary.csv", aggregate_rows)
    _write_csv(out_dir / "sweep_run_metrics.csv", all_run_summaries)
    _write_csv(out_dir / "sweep_episodes.csv", all_rows)
    _write_csv(out_dir / "sweep_per_config.csv", per_config_rows)

    throughput = len(tasks) / max(wall, 1e-9)
    print(
        f"\n  grounding LLM calls: {total_calls} "
        f"(expected 0 for a complete warm cache)"
    )
    print(
        f"  {wall:.1f}s wall | {throughput:.2f} tasks/s across "
        f"{n_workers} workers"
    )
    print(f"  outputs written to {out_dir}/:")
    print("    sweep_summary.csv       mean +/- std columns across runs")
    print("    sweep_run_metrics.csv   one scalar row per variant/run")
    print("    sweep_episodes.csv      raw episode audit")
    print("    sweep_per_config.csv    per-config late metrics, mean +/- std")


if __name__ == "__main__":
    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass
    main()