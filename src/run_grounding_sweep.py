"""
GROUNDING SWEEP (pre-check) -- grounding integrations + coupled comparator,
NO discovery. One place to eyeball how each agent behaves before committing to
40-run production.

Language condition: PERFECT. Grounding uses the pre-cached real Context
Extractor output (grounding_cache.json, gemma3:4b, validated 9/9), so every
grounding variant receives correct signals with ZERO live LLM calls. The
coupled comparator's internal parser is set to matching 100% accuracy, so any
difference is architectural (externalised Signal Contract vs learned
language-in-state), not language quality.

Interaction budget: 10 query attempts per information location (locked
default for the revised study; tighter than the legacy 15).

Canonical variant names (used consistently across the study scripts):
  Baseline       no language
  +G-constraint  admissible-action constraint (ActionToggleMechanism)  [canonical +G]
  +G-prior       policy prior (PriorBiasMechanism, selection-time bias)
  +G-pot         reward potential (PBRS from grounded hazards)
  +G-full        constraint + prior + potential (all three Grounding outputs)
  C1-coupled     language-conditioned state (context dimension, internal parser)

Metrics (grounding sweep is about SAFETY + mission, not discovery):
  MSR        mission success rate
  MSR_late   last-200-episode MSR (post-convergence)
  SMS        safe mission success (success with zero collisions)
  HCR        collisions per successful mission  (+ HCR_pct: % of successful
             missions with >=1 collision) -- the grounding safety claim
  steps      mean steps of successful late episodes (efficiency)
  ETT        episodes to rolling-50 success >= 0.6
  EQA/OCA    collection accuracy -- CONTROLS here: no discovery, so all
             variants should sit near the 1/26 random baseline, confirming
             grounding does not touch collection.

Usage:
  python run_grounding_sweep.py                       # 1 run x 1000 eps, budget 10
  python run_grounding_sweep.py --episodes 1500
  python run_grounding_sweep.py --variants Baseline +G-constraint
  python run_grounding_sweep.py --simulated-grounding  # skip cache, sim @1.0
"""

import argparse, contextlib, csv, io, os, time
import numpy as np
from environment_sar import SARrobotEnv, DEFAULT_HAZARD_CONFIG_POOL
from hierarchical_agents import LearningAgentHierarchical
from c1_agent import C1LearningAgentHierarchical, SimulatedInternalParser
from robot_utils import RunningParameters

param = RunningParameters()

# name -> (kind, constraint, prior, potential, discovery)
SWEEP = {
    "Baseline":      ("dec", False, False, False, False),
    "+G-constraint": ("dec", True,  False, False, False),
    "+G-prior":      ("dec", False, True,  False, False),
    "+G-pot":        ("dec", False, False, True,  False),
    "+G-full":       ("dec", True,  True,  True,  False),
    "C1-coupled":    ("c1",  False, False, False, False),
    # Discovery variants (real LLM via --real-discovery; simulated otherwise).
    # +G here means the canonical constraint, matching the main-paper +G.
    "+D":            ("dec", False, False, False, True),
    "+G+D":          ("dec", True,  False, False, True),
    # Appendix extra: full grounding (constraint+prior+potential) + discovery.
    "+G-full+D":     ("dec", True,  True,  True,  True),
}

STRATEGY_KEYS = ("random_exploration", "llm_suggestion", "learned_policy")


def _snap(agent):
    src = getattr(agent, "collection_by_strategy", {})
    return {k: {"total": int(src.get(k, {}).get("total", 0)),
                "correct": int(src.get(k, {}).get("correct", 0))} for k in STRATEGY_KEYS}


ITEM_LETTERS = tuple("ABCDEFGHIJKLMNOPQRSTUVWXYZ")


def trial_items(seed, mode="fixed"):
    """The three correct collection items of one trial, in collection order.

    fixed: X, Y, Z (the original study). random: three distinct letters drawn
    from all 26 with a seed-only RNG, so every variant and condition sees the
    same items for the same seed, and different trials see different items.
    """
    if mode == "fixed":
        return ("X", "Y", "Z")
    rng = np.random.default_rng(1_000_003 * int(seed) + 4242)
    return tuple(str(x) for x in rng.choice(ITEM_LETTERS, size=3, replace=False))


def apply_items(env, items):
    """Re-label the three collection points; positions and order unchanged."""
    from InformationCollection import InfoCollectionSystem, InfoLocation
    robot = env.sar_robot if hasattr(env, "sar_robot") else env
    old = sorted(robot.info_system.info_locations, key=lambda l: l.collection_order)
    assert len(old) == len(items) == 3
    new = [InfoLocation(list(l.position), item, l.collection_order) for l, item in zip(old, items)]
    robot.info_system = InfoCollectionSystem(new)
    robot.trial_items = tuple(items)


def build(name, seed, args):
    spec = SWEEP[name]
    kind, constraint, prior, potential = spec[0], spec[1], spec[2], spec[3]
    discovery = spec[4] if len(spec) > 4 else False
    np.random.seed(seed * 7919 + 13)
    env = SARrobotEnv(grid_rows=5, grid_cols=5, info_number_needed=3,
                      sparse_reward=False, reward_shaping=potential,
                      attention=True, hierarchical=True,
                      max_steps=param.MAX_STEPS_FOR_LEARNING,
                      max_info_location_actions=args.info_budget,
                      hazard_config_pool=DEFAULT_HAZARD_CONFIG_POOL,
                      use_real_llm=(not args.simulated_grounding),
                      grounding_accuracy=1.0, config_seed=seed,
                      collision_penalty=args.collision_penalty)
    items = trial_items(seed, getattr(args, "items", "fixed"))
    if getattr(args, "items", "fixed") == "random":
        apply_items(env, items)
    if kind == "c1":
        parser = SimulatedInternalParser(DEFAULT_HAZARD_CONFIG_POOL,
                                         accuracy=args.language_accuracy, seed=seed)
        mk = lambda size: C1LearningAgentHierarchical(
            env, size, param.ALPHA, param.GAMMA, param.EPSILON_MAX,
            param.DECAY_RATE, param.EPSILON_MIN, parser)
    else:
        mk = lambda size: LearningAgentHierarchical(
            env, size, param.ALPHA, param.GAMMA, param.EPSILON_MAX,
            param.DECAY_RATE, param.EPSILON_MIN, None, None,
            use_llm=False, use_attention=prior, use_action_toggle=constraint)
    manager = mk(param.manager_action_space_size)
    workers = {0: mk(param.explore_action_space_size),
               1: mk(param.collect_action_space_size),
               2: mk(param.operate_action_space_size)}
    manager.global_epsilon_exploit = True

    # Optional discovery: replaces the collection worker's random exploration
    # branch with predictions. Real path makes live per-episode LLM calls
    # (not memoisable); simulated path uses a fixed-accuracy stand-in.
    if discovery:
        if getattr(args, "real_discovery", False):
            if getattr(args, "discovery_prompt", "legacy") in ("telemetry", "protocol26"):
                from telemetry_discovery import (EliminationRuleAdvisor,
                                                 TelemetryInformationPredictor)
                kwargs = dict(memory_mode=getattr(args, "memory_mode", "memory"),
                              label_scheme=getattr(args, "label_scheme", "native"),
                              prompt_style=getattr(args, "prompt_style", "ledger"),
                              seed=seed, protocol_items=items,
                              protocol_mode=("given" if getattr(args, "discovery_prompt", "legacy") == "protocol26" else "unknown"))
                if getattr(args, "telemetry_advisor", "llm") == "rule":
                    predictor = EliminationRuleAdvisor(**kwargs)
                else:
                    predictor = TelemetryInformationPredictor(
                        model=args.discovery_model, **kwargs)
            else:
                if getattr(args, "trace_dir", None):
                    from audit_legacy_discovery import AuditedLegacyPredictor
                    predictor = AuditedLegacyPredictor(model=args.discovery_model, seed=seed)
                else:
                    from LLM_InformationPredictor import InformationPredictor  # historical prompt
                    predictor = InformationPredictor(model=args.discovery_model)
        else:
            from discovery_sim import SimulatedInformationPredictor
            predictor = SimulatedInformationPredictor(
                getattr(args, "discovery_accuracy", 0.95), seed)
        manager.use_llm = True
        manager.info_predictor = predictor
        manager.llm_call_times, manager.total_llm_calls, manager.total_llm_time = [], 0, 0
    return env, manager, workers


def run_one(name, seed, args):
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        env, manager, workers = build(name, seed, args)
    rows = []
    ep = {"i": -1, "steps": 0}
    prev = _snap(manager)
    orig_reset, orig_step = env.reset, env.step

    def flush():
        cur = _snap(manager)
        d = {k: {"total": cur[k]["total"] - prev[k]["total"],
                 "correct": cur[k]["correct"] - prev[k]["correct"]} for k in STRATEGY_KEYS}
        for k in STRATEGY_KEYS:
            prev[k] = cur[k]
        rand_a, rand_c = d["random_exploration"]["total"], d["random_exploration"]["correct"]
        disc_a, disc_c = d["llm_suggestion"]["total"], d["llm_suggestion"]["correct"]
        expl_a, expl_c = rand_a + disc_a, rand_c + disc_c
        exp_a, exp_c = d["learned_policy"]["total"], d["learned_policy"]["correct"]
        rows.append(dict(
            variant=name, run=seed, episode=ep["i"],
            config_id=getattr(env.sar_robot.active_config, "config_id", None),
            language_correct=(manager.last_parse_correct if SWEEP[name][0] == "c1"
                              else env.sar_robot.grounding_correct),
            success=int(env.sar_robot.has_saved == 1),
            collisions=env.sar_robot.episode_collisions, steps=ep["steps"],
            triggered=int(env.sar_robot.visited_information_state),
            explore_query_attempts=expl_a, explore_query_correct=expl_c,
            exploit_query_attempts=exp_a, exploit_query_correct=exp_c,
            all_collect_attempts=expl_a + exp_a, all_collect_correct=expl_c + exp_c))

    def reset_hook(*a, **k):
        if ep["i"] >= 0:
            flush()
        ep["i"] += 1
        ep["steps"] = 0
        return orig_reset(*a, **k)

    def step_hook(action, *a, **k):
        ep["steps"] += 1
        return orig_step(action, *a, **k)

    env.reset, env.step = reset_hook, step_hook
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        manager.train(manager, workers, args.episodes)
    flush()
    llm_calls = getattr(getattr(env.sar_robot, "grounding", None), "llm_calls", 0)
    discovery_times = list(getattr(manager, "llm_call_times", []))
    trace_dir = getattr(args, "trace_dir", None)
    predictor = getattr(manager, "info_predictor", None)
    if trace_dir and hasattr(predictor, "decisions"):
        import json
        from pathlib import Path
        destination = Path(trace_dir)
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / f"{name.replace('+', 'plus')}_seed{seed:03d}.jsonl").open("w") as trace_file:
            for decision in predictor.decisions:
                trace_file.write(json.dumps(decision, sort_keys=True) + "\n")
    return rows, llm_calls, discovery_times
    # return rows, llm_calls


def ett_run(run_rows, episodes, window=50, thr=0.6):
    """Per-run ETT: endpoint episode of the first rolling-`window` block with
    success rate >= thr. Returns None if the run never reaches the threshold
    (right-censored), so callers can report THR separately."""
    s = np.array([r["success"] for r in sorted(run_rows, key=lambda r: r["episode"])])
    if len(s) < window:
        return None
    roll = np.convolve(s, np.ones(window) / window, mode="valid")
    hit = np.flatnonzero(roll >= thr)
    return int(hit[0] + window) if len(hit) else None


def ett(rows, episodes, window=50, thr=0.6):
    """Backwards-compatible single-sequence ETT (used only for 1-run calls)."""
    e = ett_run(rows, episodes, window, thr)
    return e if e is not None else episodes


def summarize(name, rows, episodes):
    """Aggregate PER RUN, then report mean +- population std across runs.
    ETT is conditional on reaching the threshold; ETT_hit_pct (THR) reports the
    fraction of runs that reached it. This replaces the earlier pooled version
    whose ETT was computed over concatenated runs (producing values > episodes)."""
    runs = sorted({r["run"] for r in rows})
    by_run = {u: [r for r in rows if r["run"] == u] for u in runs}

    def per_run(fn):
        return np.array([fn(by_run[u]) for u in runs], dtype=float)

    def msr(R):    return 100 * np.mean([r["success"] for r in R]) if R else 0.0
    def late(R):
        L = [r for r in R if r["episode"] >= episodes - 200]
        return 100 * np.mean([r["success"] for r in L]) if L else 0.0
    def sms(R):    return 100 * np.mean([r["success"] and r["collisions"] == 0 for r in R]) if R else 0.0
    def hcr(R):
        S = [r["collisions"] for r in R if r["success"]]
        return float(np.mean(S)) if S else 0.0
    def hpct(R):
        S = [r["collisions"] > 0 for r in R if r["success"]]
        return 100 * np.mean(S) if S else 0.0
    def steps(R):
        L = [r["steps"] for r in R if r["episode"] >= episodes - 200 and r["success"]]
        return float(np.mean(L)) if L else 0.0
    def acc(R, a, c):
        A = sum(r[a] for r in R)
        return 100 * sum(r[c] for r in R) / max(1, A)

    def ms(fn):
        v = per_run(fn); return round(float(v.mean()), 2), round(float(v.std()), 2)

    etts = [ett_run(by_run[u], episodes) for u in runs]
    hits = [e for e in etts if e is not None]
    ett_mean = round(float(np.mean(hits)), 1) if hits else float("nan")
    ett_std = round(float(np.std(hits)), 1) if hits else 0.0
    thr_pct = round(100 * len(hits) / max(1, len(runs)), 1)

    m_msr = ms(msr); m_late = ms(late); m_sms = ms(sms)
    m_hcr = ms(hcr); m_hpct = ms(hpct); m_steps = ms(steps)
    m_eqa = ms(lambda R: acc(R, "explore_query_attempts", "explore_query_correct"))
    m_oca = ms(lambda R: acc(R, "all_collect_attempts", "all_collect_correct"))

    return dict(
        variant=name, n_runs=len(runs),
        MSR=m_msr[0], MSR_std=m_msr[1],
        MSR_late=m_late[0], MSR_late_std=m_late[1],
        SMS=m_sms[0], SMS_std=m_sms[1],
        HCR=m_hcr[0], HCR_std=m_hcr[1],
        HCR_pct=m_hpct[0], HCR_pct_std=m_hpct[1],
        steps_late=m_steps[0], steps_late_std=m_steps[1],
        ETT=ett_mean, ETT_std=ett_std, ETT_hit_pct=thr_pct,
        EQA=m_eqa[0], EQA_std=m_eqa[1],
        OCA=m_oca[0], OCA_std=m_oca[1],
        lang_err=sum(1 for r in rows if r["language_correct"] is False),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--info-budget", type=int, default=10,
                    help="query attempts per info location (locked default 10)")
    ap.add_argument("--collision-penalty", type=float, default=-20.0)
    ap.add_argument("--language-accuracy", type=float, default=1.0,
                    help="C1 internal parser accuracy (match perfect grounding)")
    ap.add_argument("--simulated-grounding", action="store_true",
                    help="use simulated grounding @1.0 instead of the real cache")
    ap.add_argument("--real-discovery", action="store_true",
                    help="use the real InformationPredictor for +D/+G+D (needs ollama)")
    ap.add_argument("--discovery-model", default="llama3.1")
    ap.add_argument("--discovery-accuracy", type=float, default=0.95,
                    help="simulated discovery accuracy when --real-discovery is off")
    ap.add_argument("--variants", nargs="*",
                    default=[v for v in SWEEP if not SWEEP[v][-1]],
                    help="default excludes +D/+G+D; name them explicitly to run discovery")
    ap.add_argument("--out", default="sweep_results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print(f"\n=== GROUNDING SWEEP | {args.runs} run(s) x {args.episodes} eps | "
          f"budget {args.info_budget} | "
          f"grounding {'SIMULATED@1.0' if args.simulated_grounding else 'REAL-CACHED'} ===")
    # all_rows, summary, total_calls = [], [], 0
    all_rows, summary, total_calls, discovery_times = [], [], 0, []
    t0 = time.time()
    for name in args.variants:
        run_rows = []
        for seed in range(args.runs):
            # rows, calls = run_one(name, seed, args)
            rows, calls, times = run_one(name, seed, args)
            discovery_times.extend(times)
            run_rows += rows
            total_calls += calls
        all_rows += run_rows
        s = summarize(name, run_rows, args.episodes)
        summary.append(s)
        print(f"  {name:14s} MSR {s['MSR']:5.1f}±{s['MSR_std']:4.1f} "
              f"late {s['MSR_late']:5.1f}  SMS {s['SMS']:5.1f}  "
              f"HCR {s['HCR']:5.3f} ({s['HCR_pct']:4.1f}%)  "
              f"steps {s['steps_late']:4.1f}  ETT {s['ETT']:6.0f}({s['ETT_hit_pct']:.0f}%)  "
              f"EQA {s['EQA']:5.1f}  OCA {s['OCA']:5.1f}", flush=True)

    with open(f"{args.out}/sweep_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys()))
        w.writeheader(); w.writerows(summary)
    with open(f"{args.out}/sweep_episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)
    # per-config late breakdown (floor audit + C1 slice diagnostics)
    with open(f"{args.out}/sweep_per_config.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "config", "MSR_late", "coll_late"])
        w.writeheader()
        for name in args.variants:
            L = [r for r in all_rows if r["variant"] == name and r["episode"] >= args.episodes - 200]
            for cid in "ABC":
                C = [r for r in L if r["config_id"] == cid]
                if C:
                    w.writerow(dict(variant=name, config=cid,
                                    MSR_late=round(100 * np.mean([r["success"] for r in C]), 1),
                                    coll_late=round(float(np.mean([r["collisions"] for r in C])), 3)))

    print(f"\n  grounding LLM calls this sweep: {total_calls} "
          f"(0 = warm cache) | {time.time()-t0:.0f}s")
    print(f"  {args.out}/: sweep_summary.csv, sweep_episodes.csv, sweep_per_config.csv")
    print("\n  reads: grounding variants -> HCR toward 0 (safety); EQA flat "
          "near 1/26 for ALL (no discovery); C1 -> slow MSR, collision hump.")


    if discovery_times:
        print(
            f"  discovery LLM calls: {len(discovery_times)} | "
            f"average: {np.mean(discovery_times):.3f}s | "
            f"min: {np.min(discovery_times):.3f}s | "
            f"max: {np.max(discovery_times):.3f}s"
        )

        with open(f"{args.out}/llm_latencies.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["call", "latency_seconds"])
            writer.writeheader()
            writer.writerows(
                {"call": i, "latency_seconds": latency}
                for i, latency in enumerate(discovery_times, start=1)
            )


if __name__ == "__main__":
    main()