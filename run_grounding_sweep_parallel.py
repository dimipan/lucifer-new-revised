"""
PARALLEL grounding sweep -- leverages multiple CPU cores.

Safe to parallelise because every (variant, run) task is fully independent:
its own environment, its own agent/Q-tables, its own seeded RNG, and a
READ-ONLY warm grounding cache (no LLM calls, no shared mutable state). The
unit of work is a single (variant, run) pair, so all cores stay saturated
even though C1 is slower than the others (load balances naturally across the
240 tasks of a 6-variant x 40-run sweep).

This runner reuses run_grounding_sweep.run_one and summarize verbatim, so it
produces byte-identical per-episode logs and metrics to the serial script --
only the scheduling differs. Determinism is preserved: results depend only on
(variant, run) seeds, not on execution order or worker count.

Usage:
  python run_grounding_sweep_parallel.py                      # 40 runs, all cores
  python run_grounding_sweep_parallel.py --runs 10            # quick pre-check
  python run_grounding_sweep_parallel.py --workers 8
  python run_grounding_sweep_parallel.py --variants Baseline +G-full
"""

import argparse, csv, os, time
import multiprocessing as mp
import numpy as np

import run_grounding_sweep as g   # reuse SWEEP, run_one, summarize, ett


def _task(args_tuple):
    """Worker entry point: run ONE (variant, run). Returns (variant, rows)."""
    variant, seed, ns = args_tuple
    rows, llm_calls = g.run_one(variant, seed, ns)
    return variant, seed, rows, llm_calls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--info-budget", type=int, default=10)
    ap.add_argument("--collision-penalty", type=float, default=-20.0)
    ap.add_argument("--language-accuracy", type=float, default=1.0)
    ap.add_argument("--simulated-grounding", action="store_true")
    ap.add_argument("--variants", nargs="*", default=list(g.SWEEP))
    ap.add_argument("--workers", type=int, default=0,
                    help="process count (0 = all available cores)")
    ap.add_argument("--out", default="sweep_results_parallel")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # Namespace passed to run_one (must carry the fields it reads).
    ns = argparse.Namespace(
        runs=args.runs, episodes=args.episodes, info_budget=args.info_budget,
        collision_penalty=args.collision_penalty,
        language_accuracy=args.language_accuracy,
        simulated_grounding=args.simulated_grounding,
        variants=args.variants, out=args.out)

    tasks = [(v, s, ns) for v in args.variants for s in range(args.runs)]
    n_workers = args.workers or mp.cpu_count()
    n_workers = min(n_workers, len(tasks))

    print(f"\n=== PARALLEL GROUNDING SWEEP ===")
    print(f"  {len(args.variants)} variants x {args.runs} runs = {len(tasks)} tasks")
    print(f"  {n_workers} worker process(es) | budget {args.info_budget} | "
          f"grounding {'SIMULATED@1.0' if args.simulated_grounding else 'REAL-CACHED (no LLM)'}")

    t0 = time.time()
    # chunksize=1 keeps load balanced when C1 tasks are slower than others.
    with mp.Pool(processes=n_workers) as pool:
        results = pool.map(_task, tasks, chunksize=1)
    wall = time.time() - t0

    # regroup rows by variant, preserving run order
    by_variant = {v: [] for v in args.variants}
    total_calls = 0
    for variant, seed, rows, calls in results:
        by_variant[variant] += rows
        total_calls += calls

    all_rows, summary = [], []
    for name in args.variants:
        rows = sorted(by_variant[name], key=lambda r: (r["run"], r["episode"]))
        all_rows += rows
        s = g.summarize(name, rows, args.episodes)
        summary.append(s)
        print(f"  {name:14s} MSR {s['MSR']:5.1f} late {s['MSR_late']:5.1f}  "
              f"SMS {s['SMS']:5.1f}  HCR {s['HCR']:5.3f} ({s['HCR_pct']:4.1f}%)  "
              f"steps {s['steps_late']:4.1f}  ETT {s['ETT']:4d}  "
              f"EQA {s['EQA']:4.1f}  OCA {s['OCA']:4.1f}")

    with open(f"{args.out}/sweep_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)
    with open(f"{args.out}/sweep_episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    with open(f"{args.out}/sweep_per_config.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "config", "MSR_late", "coll_late"])
        w.writeheader()
        for name in args.variants:
            L = [r for r in all_rows if r["variant"] == name
                 and r["episode"] >= args.episodes - 200]
            for cid in "ABC":
                C = [r for r in L if r["config_id"] == cid]
                if C:
                    w.writerow(dict(variant=name, config=cid,
                                    MSR_late=round(100 * np.mean([r["success"] for r in C]), 1),
                                    coll_late=round(float(np.mean([r["collisions"] for r in C])), 3)))

    tput = len(tasks) / wall
    print(f"\n  grounding LLM calls: {total_calls} (0 = warm cache) | "
          f"{wall:.0f}s wall | {tput:.1f} tasks/s across {n_workers} workers")
    print(f"  {args.out}/: sweep_summary.csv, sweep_episodes.csv, sweep_per_config.csv")
    print(f"  plot with: python plot_learning_curves.py --in {args.out}")


if __name__ == "__main__":
    # 'spawn' avoids fork-related issues with numpy/BLAS threads on some
    # platforms; each worker re-imports cleanly and reads the cache read-only.
    try:
        mp.set_start_method("spawn")
    except RuntimeError:
        pass
    main()
