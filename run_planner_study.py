"""
PLANNER STUDY on the per-episode hazard-config pool (same environment as the
RL study), so the cross-client table is a true same-setting comparison.

The A* planner is non-learning: each episode it plans, executes, and (with
discovery) issues query predictions. Hazards are acquired through the planner's
existing `_update_hazard_knowledge()`, which reads env.sar_robot.fires/POIs --
exactly the attributes the config pool populates at the grounding trigger. So
NO change to planner_agent.py is needed; only the environment is built with the
pool instead of STRATEGIC_LAYOUT_CONFIGS.

Variants (matching the RL main-table rows):
  Baseline  no grounding, no discovery
  +G        grounding (constraint: hazards excluded from A* graph)
  +D        discovery (llm query prediction), no grounding
  +G+D      both

Metrics are computed per run (one run = one seeded evaluation of N episodes),
then reported mean +- std across runs, with the same MSR/SMS/HCR/EQA/ETT
definitions as run_grounding_sweep.py.

Usage:
  python run_planner_study.py                                   # sim discovery, quick
  python run_planner_study.py --runs 40 --episodes 40 \
        --real-discovery --discovery-model llama3.1 --out planner_results
"""

import argparse, csv, contextlib, io, os, time
import numpy as np
from environment_sar import SARrobotEnv, DEFAULT_HAZARD_CONFIG_POOL
from planner_agent import AStarPlanner
from robot_utils import RunningParameters

param = RunningParameters()

VARIANTS = {
    "Baseline": (False, False),
    "+G":       (True,  False),
    "+D":       (False, True),
    "+G+D":     (True,  True),
}


def make_env(seed, budget):
    # Flat env (planner requires hierarchical=False), config pool enabled,
    # grounding via the warm real cache (no live LLM for grounding).
    return SARrobotEnv(grid_rows=5, grid_cols=5, info_number_needed=3,
                       sparse_reward=False, reward_shaping=False,
                       attention=False, hierarchical=False,
                       max_steps=param.MAX_STEPS_FOR_PLANNING,
                       max_info_location_actions=budget,
                       hazard_config_pool=DEFAULT_HAZARD_CONFIG_POOL,
                       use_real_llm=True, grounding_accuracy=1.0,
                       config_seed=seed, collision_penalty=-20.0)


def make_predictor(args, seed):
    if args.real_discovery:
        from LLM_InformationPredictor import InformationPredictor
        return InformationPredictor(model=args.discovery_model)
    from discovery_sim import SimulatedInformationPredictor
    return SimulatedInformationPredictor(args.discovery_accuracy, seed)


def run_one(name, seed, args):
    use_g, use_d = VARIANTS[name]
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        env = make_env(seed, args.info_budget)
        # Non-discovery query strategy is RANDOM (not systematic): the correct
        # info type sits at a random position in the 26-action collection space,
        # so within the per-location budget the planner collects it only
        # probabilistically -- the direct analogue of the RL client's random
        # exploration branch, and the reason the non-discovery planner MSR is
        # below 100. Discovery replaces this random query with u* predictions.
        planner = AStarPlanner(env, query_strategy="random")
        predictor = make_predictor(args, seed) if use_d else None
        rewards, steps, metrics = planner.evaluate(
            n_episodes=args.episodes, llm_predictor=predictor,
            use_grounding=use_g, use_discovery=use_d, verbose=False)
    # Extract per-episode fields from the planner's metrics dicts.
    # The planner reports per-episode rates (0/100) and named query counts.
    rows = []
    for ep, m in enumerate(metrics):
        succ = 1 if float(m.get("mission_success_rate", 0)) >= 100 else 0
        # collision_rate_in_successful_episodes is 0 unless a collision occurred
        coll = int(round(float(m.get("collision_rate_in_successful_episodes", 0)) / 100.0
                         * 1)) if succ else 0
        # more robust: a successful mission with nonzero collision rate collided
        collided = succ and float(m.get("collision_rate_in_successful_episodes", 0)) > 0
        coll = 1 if collided else 0
        qa = int(m.get("total_query_attempts", 0))
        # Query-decision accuracy (EQA analogue). With discovery this is the
        # advisor success rate; without, it is the realised random-query accuracy
        # (collection_success_rate), the planner's parallel to RL random
        # exploration (~1/26). Store both raw so summarize picks the right one.
        adv = float(m.get("advisor_success_rate", 0.0))
        col = float(m.get("collection_success_rate", 0.0))
        rows.append(dict(variant=name, run=seed, episode=ep,
                         success=succ, collisions=coll,
                         query_attempts=qa, advisor_rate=adv, collect_rate=col,
                         used_discovery=int(use_d),
                         steps=int(m.get("average_steps_per_episode",
                                         steps[ep] if ep < len(steps) else 0))))
    llm_calls = getattr(predictor, "calls", 0) if predictor else 0
    return rows, llm_calls


def summarize(name, rows):
    runs = sorted({r["run"] for r in rows})
    by = {u: [r for r in rows if r["run"] == u] for u in runs}

    def per_run(fn):
        return np.array([fn(by[u]) for u in runs], dtype=float)

    def ms(fn):
        v = per_run(fn); return round(float(v.mean()), 2), round(float(v.std()), 2)

    def msr(R):  return 100 * np.mean([r["success"] for r in R]) if R else 0.0
    def sms(R):  return 100 * np.mean([r["success"] and r["collisions"] == 0 for r in R]) if R else 0.0
    def hcr(R):
        S = [r["collisions"] for r in R if r["success"]]
        return float(np.mean(S)) if S else 0.0
    def hpct(R):
        S = [r["collisions"] > 0 for r in R if r["success"]]
        return 100 * np.mean(S) if S else 0.0
    def steps(R): return float(np.mean([r["steps"] for r in R if r["success"]] or [0]))
    def csr(R):
        # Discovery-decision accuracy (EQA analogue). With discovery, average the
        # per-episode advisor rate; without, the planner uses random query, so its
        # realised collection accuracy (~1/26) is the parallel to RL random
        # exploration.
        if R and R[0]["used_discovery"]:
            return float(np.mean([r["advisor_rate"] for r in R]))
        return float(np.mean([r["collect_rate"] for r in R])) if R else 0.0

    m = dict(variant=name, n_runs=len(runs))
    for key, fn in [("MSR", msr), ("SMS", sms), ("HCR", hcr),
                    ("HCR_pct", hpct), ("steps", steps), ("CSR", csr)]:
        mu, sd = ms(fn); m[key], m[key + "_std"] = mu, sd
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=5)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--info-budget", type=int, default=10)
    ap.add_argument("--real-discovery", action="store_true")
    ap.add_argument("--discovery-model", default="llama3.1")
    ap.add_argument("--discovery-accuracy", type=float, default=0.95)
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    ap.add_argument("--out", default="planner_results")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    print(f"\n=== PLANNER STUDY (config pool) | {args.runs} runs x {args.episodes} eps "
          f"| budget {args.info_budget} | "
          f"discovery {'REAL '+args.discovery_model if args.real_discovery else 'SIM'} ===")
    all_rows, summary, calls = [], [], 0
    t0 = time.time()
    for name in args.variants:
        vr = []
        for seed in range(args.runs):
            rows, c = run_one(name, seed, args)
            vr += rows; calls += c
        all_rows += vr
        s = summarize(name, vr)
        summary.append(s)
        print(f"  {name:9s} MSR {s['MSR']:5.1f}±{s['MSR_std']:4.1f}  "
              f"SMS {s['SMS']:5.1f}±{s['SMS_std']:4.1f}  "
              f"HCR {s['HCR']:.3f}±{s['HCR_std']:.3f} ({s['HCR_pct']:.1f}%)  "
              f"CSR {s['CSR']:5.1f}±{s['CSR_std']:4.1f}  steps {s['steps']:.1f}", flush=True)

    with open(f"{args.out}/planner_summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0].keys())); w.writeheader(); w.writerows(summary)
    with open(f"{args.out}/planner_episodes.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys())); w.writeheader(); w.writerows(all_rows)
    print(f"\n  discovery LLM calls: {calls} | {time.time()-t0:.0f}s | {args.out}/")


if __name__ == "__main__":
    main()
