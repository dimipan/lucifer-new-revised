#!/usr/bin/env python3
"""Publication-oriented launcher for the two RL Discovery conditions.

Condition A: supplied collection protocol, complete 26-action LLM choice set.
Condition B: feedback-only prompt, with native/permuted labels and optional
             no-cross-episode-memory control.

No model weights are trained. A fresh predictor + ChatOllama client is built for
*each seed*. Per-seed cross-episode memory is retained until that seed ends;
it is never shared between seeds. Ollama may keep weights loaded on its server
for performance, but no conversation history is passed between model calls.

    python run_discovery.py A --model llama3.1
    python run_discovery.py B --model llama3.1 --labels both
    python run_discovery.py B --model gemma4:e2b --labels permuted --memory-ablation
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import os
import re
import shutil
import subprocess
from datetime import datetime, timezone
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_VARIANTS = ["+D", "+G+D", "+G-full+D"]
ALIAS = {"+Full+D": "+G-full+D", "+G-full+D": "+G-full+D", "+G+D": "+G+D", "+D": "+D"}


def model_slug(name: str) -> str:
    name = name.strip()
    base = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("._")[:55] or "model"
    return f"{base}_{hashlib.sha256(name.encode()).hexdigest()[:8]}"


def require_runtime(real: bool, model: str, skip_model_check: bool) -> str | None:
    modules = ["numpy", "gymnasium", "matplotlib", "tqdm"]
    if real:
        modules += ["langchain_ollama", "langchain_core"]
    missing = [m for m in modules if importlib.util.find_spec(m) is None]
    if missing:
        raise SystemExit("Missing Python dependencies: " + ", ".join(missing)
                         + "\nInstall: python -m pip install -r requirements_telemetry.txt")
    if real and not skip_model_check:
        cli = shutil.which("ollama")
        if not cli:
            raise SystemExit("Ollama CLI not found. Install Ollama, or pass --skip-model-check "
                             "if you use a remote Ollama server without its CLI.")
        try:
            result = subprocess.run([cli, "list"], capture_output=True, text=True, timeout=30)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise SystemExit(f"Unable to query Ollama models: {exc}") from exc
        if result.returncode != 0:
            raise SystemExit(f"Ollama unavailable: {result.stderr.strip() or result.stdout.strip()}")
        installed = [row.split()[0] for row in result.stdout.splitlines()[1:] if row.strip()]
        normalize = lambda x: x if ":" in x else x + ":latest"
        if normalize(model) not in [normalize(x) for x in installed]:
            raise SystemExit(f"Model {model!r} is not listed by Ollama. Installed: {installed}. "
                             f"Pull with: ollama pull {model}")
        for row in result.stdout.splitlines()[1:]:
            fields = row.split()
            if fields and normalize(fields[0]) == normalize(model):
                return fields[1] if len(fields) > 1 else None
    return None


def read_csv(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    cols = list(dict.fromkeys(k for row in rows for k in row))
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def aggregate(out_root: Path) -> None:
    """Regenerate merged CSVs from successfully completed, isolated conditions."""
    summaries, runs, maps, decisions = [], [], [], []
    for manifest_path in sorted(out_root.rglob("manifest.json")):
        output = manifest_path.parent
        if not (output / "sweep_summary.csv").exists():
            continue
        meta = json.loads(manifest_path.read_text())
        mode = str(meta["prompt_mode"])
        condition = ("A-historical" if mode == "legacy" else "A" if mode == "protocol26"
                     else "R" if mode == "reference" else "B")
        label = meta.get("label_scheme", "native")
        model = meta.get("discovery_model", "")
        memory = meta.get("memory_mode", "")
        attr = {"condition": condition, "items": meta.get("items", "fixed"), "labels": label, "model": model,
                "memory_mode": memory, "advisor": meta["advisor"],
                "prompt_mode": mode, "prompt_style": meta.get("prompt_style", "ledger"),
                "result_dir": str(output.relative_to(out_root))}
        for source, destination in (("sweep_summary.csv", summaries),
                                    ("sweep_run_metrics.csv", runs),
                                    ("seed_label_maps.csv", maps),
                                    ("advisor_decisions.csv", decisions)):
            destination.extend([{**attr, **row} for row in read_csv(output / source)])
    write_csv(out_root / "all_conditions_summary.csv", summaries)
    write_csv(out_root / "all_conditions_run_metrics.csv", runs)
    write_csv(out_root / "all_seed_label_maps.csv", maps)
    write_csv(out_root / "all_advisor_decisions.csv", decisions)

    # Pair matching seeds across label schemes, never across different models,
    # and keep memory/no-memory comparisons separate.
    by_key = {}
    for row in runs:
        if row.get("condition") not in ("A", "B"):
            continue
        key = (row["condition"], row["model"], row["advisor"], row["memory_mode"], row.get("prompt_style"),
               row["variant"], row.get("run"))
        by_key.setdefault(key, {})[row["labels"]] = row
    matched = []
    for (condition, model, advisor, memory, style, variant, seed), pair in by_key.items():
        if not ("native" in pair and "permuted" in pair):
            continue
        entry = {"condition": condition, "model": model, "advisor": advisor, "memory_mode": memory, "prompt_style": style,
                 "variant": variant, "seed": seed}
        for col in ("MSR", "SMS", "EQA", "OCA", "acquisition_pct",
                    "total_wrong_queries", "advisor_errors", "avoidable_errors",
                    "ETT_cond"):
            a, b = pair["native"].get(col), pair["permuted"].get(col)
            try:
                x, y = float(a), float(b)
                entry[f"{col}_native"] = x
                entry[f"{col}_permuted"] = y
                entry[f"{col}_permuted_minus_native"] = round(y - x, 6)
            except (TypeError, ValueError):
                pass
        matched.append(entry)
    write_csv(out_root / "paired_label_comparisons.csv", matched)
    print(f"\nCombined outputs refreshed in {out_root}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("condition", choices=["A", "B", "R", "A-historical"],
                    help="A: given protocol & all 26 actions; B: unknown protocol & all 26; "
                         "R: no-Discovery reference (Baseline, +G, +Full) with the same trial items; "
                         "A-historical: exact older three-label prompt for audit only")
    ap.add_argument("--items", choices=["random", "fixed"], default=None,
                    help="A/B/R: random (default) draws three of the 26 items per trial; "
                         "fixed: X,Y,Z every trial. A-historical: always fixed")
    ap.add_argument("--model", default="llama3.1", help="Exact Ollama model tag, e.g. llama3.1, gemma4:e2b")
    ap.add_argument("--labels", choices=["native", "permuted", "both"], default=None,
                    help="A/B: native/permuted/both (default permuted); A-historical: native only")
    ap.add_argument("--runs", type=int, default=40, help="Independent RL trials/seeds 0..N-1; default 40")
    ap.add_argument("--episodes", type=int, default=1000, help="Episodes per independent trial; default 1000")
    ap.add_argument("--variants", nargs="+", default=None, help="Discovery variants; e.g. +D +G+D +Full+D")
    ap.add_argument("--memory-ablation", dest="memory_ablation", action="store_true", default=None,
                    help="B: after the main sweep, also run no-cross-episode-memory +D")
    ap.add_argument("--no-memory-ablation", dest="memory_ablation", action="store_false",
                    help="B: omit the no-cross-episode-memory control")
    ap.add_argument("--prompt-style", choices=["ledger", "focused"], default="focused",
                    help="B only: ledger (16 Nov prompt) or focused (evidence for the current point first)")
    ap.add_argument("--advisor", choices=["real", "rule", "simulated"], default="real",
                    help="real LLM (default); rule reference or simulated SMOKE are B only")
    ap.add_argument("--out-root", type=Path, default=ROOT / "experiment_results")
    ap.add_argument("--info-budget", type=int, default=10)
    ap.add_argument("--collision-penalty", type=float, default=-20.0)
    ap.add_argument("--force", action="store_true", help="Recalculate existing trial checkpoints")
    ap.add_argument("--skip-model-check", action="store_true", help="Skip ollama list check for remote servers")
    ap.add_argument("--dry-run", action="store_true", help="Print commands/directories without launching experiments")
    ap.add_argument("--simulated-accuracy", type=float, default=1.0,
                    help="Simulated advisor accuracy; not an LLM experiment")
    args = ap.parse_args()

    if args.runs < 1 or args.episodes < 1 or args.info_budget < 1:
        ap.error("runs, episodes, and info-budget must be >= 1")
    # Labels: with random items per trial, names carry no information, so
    # native is the default everywhere; permuted remains for audit only.
    labels = args.labels or "native"
    items = "fixed" if args.condition == "A-historical" else (args.items or "random")
    if args.condition == "A-historical":
        if args.items == "random":
            ap.error("A-historical names X, Y, Z in its prompt; it always uses fixed items")
        if labels != "native":
            ap.error("A-historical reproduces the old three-choice prompt and permits native labels only")
        if args.prompt_style != "focused" and args.prompt_style != "ledger":
            ap.error("invalid prompt style")
    if args.condition in ("A", "A-historical"):
        if args.advisor != "real":
            ap.error("Protocol-aware Condition A requires a real LLM")
        if args.memory_ablation:
            ap.error("Memory ablation is defined only for telemetry condition B")
    if args.condition == "R":
        if args.memory_ablation:
            ap.error("Condition R has no advisor and no memory ablation")
        if args.variants:
            ap.error("Condition R always runs Baseline, +G-constraint and +G-full")
    if args.advisor == "simulated" and args.memory_ablation:
        ap.error("Memory ablation is not meaningful for the simulated oracle")

    memory_ablation = (args.condition == "B" if args.memory_ablation is None else args.memory_ablation)
    selected = args.variants or DEFAULT_VARIANTS
    try:
        variants = list(dict.fromkeys(ALIAS[v] for v in selected))
    except KeyError:
        ap.error("Unknown variant; choose from +D, +G+D, +Full+D")
    if memory_ablation and "+D" not in variants:
        ap.error("--memory-ablation needs +D in --variants for the paired comparison")
    if not 0.0 <= args.simulated_accuracy <= 1.0:
        ap.error("simulated-accuracy must be in [0, 1]")

    out_root = args.out_root.expanduser().resolve()
    model_root = out_root / ("no_discovery_reference" if args.condition == "R" else model_slug(args.model))
    schemes = ["native", "permuted"] if labels == "both" else [labels]
    to_run = []
    if args.condition == "R":
        output = model_root / f"condition_R_items-{items}"
        cmd = [sys.executable, str(ROOT / "run_discovery_telemetry.py"), "--reference",
               "--items", items, "--runs", str(args.runs), "--episodes", str(args.episodes),
               "--info-budget", str(args.info_budget),
               "--collision-penalty", str(args.collision_penalty), "--out", str(output)]
        if args.force:
            cmd += ["--force"]
        to_run.append((output, cmd))
        schemes = []
    for scheme in schemes:
        style = "" if args.condition == "A-historical" else f"_{args.prompt_style}"
        lab = "" if scheme == "native" else "_permuted"
        name = f"condition_{args.condition}{style}{lab}_items-{items}_{args.advisor}"
        output = model_root / name
        cmd = [sys.executable, str(ROOT / "run_discovery_telemetry.py"),
               "--advisor", args.advisor, "--discovery-model", args.model,
               "--discovery-prompt", ("legacy" if args.condition == "A-historical"
                                      else "protocol26" if args.condition == "A" else "telemetry"),
               "--label-scheme", scheme, "--memory-mode", "memory", "--items", items,
               *([] if args.condition == "A-historical" else ["--prompt-style", args.prompt_style]),
               "--runs", str(args.runs), "--episodes", str(args.episodes),
               "--info-budget", str(args.info_budget),
               "--collision-penalty", str(args.collision_penalty),
               "--variants", *variants, "--out", str(output),
               "--simulated-accuracy", str(args.simulated_accuracy)]
        if memory_ablation:
            cmd += ["--with-memory-ablation"]
        if args.force:
            cmd += ["--force"]
        to_run.append((output, cmd))

    print("LUCIFER DISCOVERY EXPERIMENT", flush=True)
    print(f"Condition={args.condition}; model={args.model!r}; labels={labels}; "
          f"advisor={args.advisor}; variants={variants}", flush=True)
    print(f"40-seed paper defaults: {args.runs} seeds x {args.episodes} episodes; "
          "fresh predictor every seed; within-seed memory persists across episodes", flush=True)
    for output, cmd in to_run:
        print(f"\nOutput: {output}", flush=True)
        print("Command: " + subprocess.list2cmdline(cmd), flush=True)
    if args.dry_run:
        return 0

    model_id = require_runtime(args.advisor == "real" and args.condition != "R", args.model, args.skip_model_check)
    # Avoid silently combining model builds under the same tag when resuming.
    model_root.mkdir(parents=True, exist_ok=True)
    metadata_path = model_root / "model_provenance.json"
    if metadata_path.exists():
        previous = json.loads(metadata_path.read_text())
        if model_id and previous.get("ollama_model_id") and previous["ollama_model_id"] != model_id:
            raise SystemExit("Ollama model identity changed since earlier trials. "
                             "Choose a fresh --out-root; do not mix model builds across seeds.")
        if previous.get("model_tag") != args.model:
            raise SystemExit("Model tag conflicts with an existing output directory")
    else:
        metadata_path.write_text(json.dumps({
            "model_tag": args.model, "ollama_model_id": model_id,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "python_version": sys.version,
            "runtime_dependencies": "see requirements_telemetry.txt",
            "note": ("No digest available; --skip-model-check may prevent detecting "
                     "an updated model under the same tag" if not model_id else "Model ID obtained from ollama list"),
        }, indent=2) + "\n")
    for output, cmd in to_run:
        print(f"\n=== Running {output.name} ===", flush=True)
        try:
            subprocess.run(cmd, check=True, cwd=ROOT)
        except subprocess.CalledProcessError as exc:
            print(f"Failed with exit code {exc.returncode}. Finished seeds can be resumed by repeating "
                  "the SAME command. No incomplete seed was accepted.", file=sys.stderr)
            # Preserve summaries from previously completed conditions.
            aggregate(out_root)
            return exc.returncode or 1
        aggregate(out_root)
    print("\nCompleted. Compare condition-specific table_candidates.csv and all_conditions_summary.csv.\n"
          "Raw telemetry decisions: traces/*.jsonl and advisor_decisions.csv.\n"
          "Independent seed/run metrics: sweep_run_metrics.csv; per-episode: sweep_episodes.csv.\n"
          "Do not use simulated/rule results as evidence of real LLM performance.", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
