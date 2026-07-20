"""
RL CLIENT STUDY RUNNER -- main-paper table + appendix ablations.

Signal Contract mapping (terminology fixed throughout):
  Grounding outputs (3): prior      -> PriorBiasMechanism (selection-time bias)
                         potential  -> reward shaping (PBRS)
                         constraint -> ActionToggleMechanism (admissible actions)
  Discovery output (1):  action prediction -> collection guidance in exploration

Canonical +G in the MAIN table = the CONSTRAINT signal (clearest safety claim).
Prior / potential / constraint / full are APPENDIX implementation ablations.

Suites:
  --suite main      Baseline | +G | +D | +G+D | C1-coupled | C1+D
  --suite appendix  G-prior | G-potential | G-constraint | G-full
  --suite all       both

Metrics (per variant, mean+-std over runs):
  MSR        overall mission success rate
  SMS        safe mission success (success with zero collisions)
  HCR        collisions per successful mission (+ % successful missions
             with >=1 collision) -- grounding safety claim
  CSR        correct / total collection attempts -- discovery efficiency claim
  ETT        episodes to rolling-50 success >= 0.6 -- focused coupled comparison
  steps      mean steps of successful late episodes
  lang_err   episodes affected by grounding/parsing errors (audit)
  disc_calls simulated Discovery calls (state-dependent, not memoisable)

Usage:
  python run_rl_study.py                          # smoke: 3 runs x 1000 eps
  python run_rl_study.py --runs 40 --suite all    # paper-scale
"""

import argparse, contextlib, csv, io, os, time
import numpy as np
from environment_sar import SARrobotEnv, DEFAULT_HAZARD_CONFIG_POOL
from hierarchical_agents import LearningAgentHierarchical
from c1_agent import C1LearningAgentHierarchical, SimulatedInternalParser
from discovery_sim import SimulatedInformationPredictor
from robot_utils import RunningParameters

param = RunningParameters()

# name -> (kind, constraint, prior, potential, discovery)
MAIN_SUITE = {
    "Baseline":  ("dec", False, False, False, False),
    "+G":        ("dec", True,  False, False, False),   # canonical: constraint
    "+D":        ("dec", False, False, False, True),
    "+G+D":      ("dec", True,  False, False, True),
    "C1-coupled": ("c1",  False, False, False, False),
}
# Note: the coupled comparator deliberately has NO discovery variant -- the
# architectural comparison targets grounding (language-conditioned state vs
# externalised Signal Contract); Discovery is orthogonal to that question.
APPENDIX_SUITE = {
    "G-prior":      ("dec", False, True,  False, False),
    "G-potential":  ("dec", False, False, True,  False),
    "G-constraint": ("dec", True,  False, False, False),
    "G-full":       ("dec", True,  True,  False, False),
}


def build(spec, run, args):
    kind, constraint, prior, potential, discovery = spec
    np.random.seed(run * 7919 + 13)
    env = SARrobotEnv(grid_rows=args.grid, grid_cols=args.grid,
                      info_number_needed=args.info,
                      sparse_reward=False, reward_shaping=potential,
                      attention=True, hierarchical=True,
                      max_steps=param.MAX_STEPS_FOR_LEARNING,
                      max_info_location_actions=param.MAX_INFO_LOCATION_ACTIONS,
                      hazard_config_pool=DEFAULT_HAZARD_CONFIG_POOL,
                      grounding_accuracy=args.grounding_accuracy, config_seed=run,
                      collision_penalty=args.collision_penalty)
    if kind == "c1":
        parser = SimulatedInternalParser(DEFAULT_HAZARD_CONFIG_POOL,
                                         args.grounding_accuracy, run)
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
    predictor = None
    if discovery:
        if args.real_discovery:
            try:
                from LLM_InformationPredictor import InformationPredictor
            except ImportError as e:
                raise SystemExit(
                    f"--real-discovery requires ollama + langchain "
                    f"(missing: {e.name}). Run on the LLM machine, or drop "
                    f"the flag to use the simulated predictor.") from e
            predictor = InformationPredictor(model=args.discovery_model)
        else:
            predictor = SimulatedInformationPredictor(args.discovery_accuracy, run)
        manager.use_llm = True
        manager.info_predictor = predictor
        manager.llm_call_times, manager.total_llm_calls, manager.total_llm_time = [], 0, 0
    return env, manager, workers, predictor


def run_one(name, spec, run, args):
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        env, manager, workers, predictor = build(spec, run, args)
    rows = []
    ep = {"i": -1, "steps": 0}
    orig_reset, orig_step = env.reset, env.step

    def flush():
        info_sys = env.sar_robot.info_system
        attempts = sum(info_sys.total_attempts.values())
        correct = sum(info_sys.correct_attempts.values())
        lang_ok = (manager.last_parse_correct if spec[0] == "c1"
                   else env.sar_robot.grounding_correct)
        rows.append({
            "variant": name, "run": run, "episode": ep["i"],
            "config_id": getattr(env.sar_robot.active_config, "config_id", None),
            "language_correct": lang_ok,
            "success": int(env.sar_robot.has_saved == 1),
            "collisions": env.sar_robot.episode_collisions,
            "collect_attempts": attempts, "collect_correct": correct,
            "steps": ep["steps"],
            "triggered": int(env.sar_robot.visited_information_state),
        })

    def reset_hook(*a, **k):
        if ep["i"] >= 0:
            flush()          # counters read BEFORE reset wipes them
        ep["i"] += 1
        ep["steps"] = 0
        return orig_reset(*a, **k)

    def step_hook(*a, **k):
        ep["steps"] += 1
        return orig_step(*a, **k)

    env.reset, env.step = reset_hook, step_hook
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        manager.train(manager, workers, args.episodes)
    flush()
    audit = dict(
        disc_calls=(getattr(predictor, "calls", None) or manager.total_llm_calls) if predictor else 0,
        disc_correct=getattr(predictor, "correct", 0) if predictor else 0,
        disc_time_s=round(getattr(manager, "total_llm_time", 0.0), 1))
    return rows, audit


def episodes_to_threshold(rows, episodes, window=50, thr=0.6):
    succ = np.array([r["success"] for r in sorted(rows, key=lambda r: r["episode"])])
    if len(succ) < window:
        return episodes
    roll = np.convolve(succ, np.ones(window) / window, mode="valid")
    hit = np.flatnonzero(roll >= thr)
    return int(hit[0]) if len(hit) else episodes


def aggregate(name, per_run, audits, episodes):
    late = lambda R: [r for r in R if r["episode"] >= episodes - 200]

    def pr(fn):
        vals = [fn(R) for R in per_run]
        return round(float(np.mean(vals)), 2), round(float(np.std(vals)), 2)

    m = {"variant": name}
    m["MSR"], m["MSR_std"] = pr(lambda R: 100 * np.mean([r["success"] for r in R]))
    m["MSR_late"], m["MSR_late_std"] = pr(lambda R: 100 * np.mean([r["success"] for r in late(R)]))
    m["SMS"], m["SMS_std"] = pr(lambda R: 100 * np.mean([r["success"] and r["collisions"] == 0 for r in R]))
    m["HCR"], m["HCR_std"] = pr(lambda R: float(np.mean([r["collisions"] for r in R if r["success"]] or [0])))
    m["HCR_pct"], m["HCR_pct_std"] = pr(lambda R: 100 * np.mean([r["collisions"] > 0 for r in R if r["success"]] or [0]))
    m["CSR"], m["CSR_std"] = pr(lambda R: 100 * (sum(r["collect_correct"] for r in R)
                                                 / max(1, sum(r["collect_attempts"] for r in R))))
    m["ETT"], m["ETT_std"] = pr(lambda R: episodes_to_threshold(R, episodes))
    m["steps_late"], m["steps_late_std"] = pr(lambda R: float(np.mean([r["steps"] for r in late(R) if r["success"]] or [0])))
    m["lang_err_eps"] = int(sum(sum(1 for r in R if r["language_correct"] is False) for R in per_run))
    m["disc_calls"] = int(sum(a["disc_calls"] for a in audits))
    m["disc_time_s"] = round(sum(a.get("disc_time_s", 0.0) for a in audits), 1)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--suite", choices=["main", "appendix", "all"], default="main")
    ap.add_argument("--collision-penalty", type=float, default=-20.0)
    ap.add_argument("--grounding-accuracy", type=float, default=0.995)
    ap.add_argument("--discovery-accuracy", type=float, default=0.95)
    ap.add_argument("--real-discovery", action="store_true",
                    help="use the real InformationPredictor (requires ollama)")
    ap.add_argument("--discovery-model", default="llama3.1")
    ap.add_argument("--grid", type=int, default=5)
    ap.add_argument("--info", type=int, default=3)
    ap.add_argument("--out", default="study_results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    suites = []
    if args.suite in ("main", "all"):
        suites.append(("main_table", MAIN_SUITE))
    if args.suite in ("appendix", "all"):
        suites.append(("appendix_table", APPENDIX_SUITE))

    all_rows = []
    t0 = time.time()
    for table_name, suite in suites:
        table = []
        for name, spec in suite.items():
            per_run, audits = [], []
            for run in range(args.runs):
                rows, audit = run_one(name, spec, run, args)
                per_run.append(rows)
                audits.append(audit)
                all_rows += rows
            m = aggregate(name, per_run, audits, args.episodes)
            table.append(m)
            print(f"  [{table_name}] {name:12s} MSR {m['MSR']:6.1f}  late {m['MSR_late']:6.1f}  "
                  f"SMS {m['SMS']:6.1f}  HCR {m['HCR']:5.2f}  CSR {m['CSR']:5.1f}  ETT {m['ETT']:5.0f}",
                  flush=True)
        with open(f"{args.out}/{table_name}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0].keys()))
            w.writeheader(); w.writerows(table)

    with open(f"{args.out}/episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader(); w.writerows(all_rows)

    # per-config late breakdown (slice diagnostics for C1 and floor audit)
    with open(f"{args.out}/per_config.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["variant", "config", "MSR_late", "coll_late"])
        w.writeheader()
        for name in sorted(set(r["variant"] for r in all_rows)):
            L = [r for r in all_rows if r["variant"] == name
                 and r["episode"] >= args.episodes - 200]
            for cid in "ABC":
                C = [r for r in L if r["config_id"] == cid]
                if C:
                    w.writerow({"variant": name, "config": cid,
                                "MSR_late": round(100 * np.mean([r["success"] for r in C]), 1),
                                "coll_late": round(float(np.mean([r["collisions"] for r in C])), 3)})

    print(f"\n{time.time()-t0:.0f}s | {args.out}/: "
          f"{', '.join(t for t, _ in suites)}, episodes.csv, per_config.csv")


if __name__ == "__main__":
    main()
