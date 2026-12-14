"""Sensitivity sweeps (no LLM).

  prior   RL client, route-prior weight W_PRIOR in {0.5,1,2,5,10,20}; +G-prior and +G-full.
  disc    Discovery accuracy p in {0.04,0.1,0.2,0.4,0.6,0.8,0.95,1.0}, SIMULATED, MEMORYLESS
          advisor: correct with probability p, otherwise uniform over the other 25 actions.
          RL client (+D, +G+D) and planner (+D, +G+D). Planner fallback DISABLED, so a
          repeated wrong answer is executed and costs a query.
  budget  Planner without Discovery, per-location query budget b in {5,10,15,20}.

All runs: information types drawn per run (trial_items(seed, "random")), ordinary
epsilon-greedy schedule (fair-prior patch), cached real grounding objects, 40 runs.
Usage: python run_sensitivity.py --sweeps prior disc budget --runs 40 --out sensitivity.csv
"""
import argparse, contextlib, csv, io, random
from multiprocessing import Pool
import numpy as np

ALL = [chr(ord("A") + i) for i in range(26)]


class SimAdvisor:
    """Error-controlled, memoryless advisor. It reads the trial's correct type (oracle)
    only to decide whether this answer is correct; it never learns from outcomes."""
    def __init__(self, p, seed, items=None):
        self.p, self.rng, self.items = p, np.random.default_rng(seed * 104729 + 7), items
        self.calls = self.correct = 0
        self.decisions = []

    def _target(self, state, env):
        info = env.sar_robot.info_system
        pos, count = [int(state[0]), int(state[1])], int(state[2])
        for loc in info.info_locations:
            if pos == list(loc.position) and count == loc.collection_order:
                return loc.info_type
        return None

    def predict(self, state, env, trajectory=None):
        target = self._target(state, env)
        if target is None:
            return "NONE", False
        self.calls += 1
        if self.rng.random() < self.p:
            self.correct += 1
            return f"COLLECT_{target}", True
        return f"COLLECT_{self.rng.choice([x for x in ALL if x != target])}", False

    # interface used by the clients; this advisor ignores outcomes
    def record_attempt(self, *a, **k): pass
    def record_step(self, *a, **k): pass
    def reset_episode(self): pass
    collection_memory = {}
    collection_order = "simulated"


def rl_job(job):
    sweep, variant, value, seed = job
    import argparse as ap
    import shaping_mechanisms as sm, run_grounding_sweep as g, discovery_sim
    from run_grounding_sweep_parallel import _install_fair_prior_patch
    _install_fair_prior_patch(1000)
    sm.PriorBiasMechanism.W_PRIOR = value if sweep == "prior" else 5.0
    args = ap.Namespace(episodes=1000, info_budget=10, collision_penalty=-20.0, language_accuracy=1.0,
                        simulated_grounding=False, real_discovery=False, items="random",
                        discovery_accuracy=(value if sweep == "disc" else 1.0))
    if sweep == "disc":
        discovery_sim.SimulatedInformationPredictor = lambda acc, sd: SimAdvisor(acc, sd)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        rows = g.run_one(variant, seed, args)[0]
    s = np.array([r["success"] for r in rows]); c = np.array([r["collisions"] for r in rows])
    qa = sum(r["explore_query_attempts"] for r in rows); qc = sum(r["explore_query_correct"] for r in rows)
    hc = c[s == 1]; e = g.ett_run(rows, 1000)
    return dict(client="RL", sweep=sweep, variant=variant, value=value, run=seed,
                MSR=100 * s.mean(), lateMSR=100 * s[800:].mean(), SMS=100 * ((s == 1) & (c == 0)).mean(),
                EQA=100 * qc / max(1, qa), HCR=float(hc.mean()) if len(hc) else 0.0,
                ETT=(e if e is not None else np.nan))


def planner_job(job):
    sweep, variant, value, seed = job
    import run_planner_discovery as rp
    from run_grounding_sweep import trial_items, apply_items
    budget = int(value) if sweep == "budget" else 10
    p = value if sweep == "disc" else None
    use_g, use_d = variant in ("+G", "+G+D"), variant in ("+D", "+G+D")
    items = trial_items(seed, "random")
    random.seed(1_000_003 * seed + 77); np.random.seed(seed * 7919 + 13)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        env = rp.make_env(seed, budget); apply_items(env, items)
        planner = rp.TelemetryPlanner(env, random.Random(7919 * seed + 3), items)
        planner.allow_fallback = False
        adv = SimAdvisor(p, seed) if use_d else None
        _, _, metrics = planner.evaluate(n_episodes=40, llm_predictor=adv,
                                         use_grounding=use_g, use_discovery=use_d)
    succ = np.array([float(m["mission_success_rate"]) >= 100 for m in metrics])
    safe = np.array([float(m["mission_success_no_collisions_rate"]) >= 100 for m in metrics])
    log = planner.log
    return dict(client="Planner", sweep=sweep, variant=variant, value=value, run=seed,
                MSR=100 * succ.mean(), lateMSR=100 * succ.mean(), SMS=100 * safe.mean(),
                EQA=(100 * np.mean([r["correct"] for r in log]) if log else np.nan),
                HCR=np.nan, ETT=np.nan)


def dispatch(job):
    return (planner_job if job[0] == "P" else rl_job)(job[1:])


def jobs(sweeps, runs):
    J = []
    if "prior" in sweeps:
        J += [("R", "prior", v, w, s) for w in (0.5, 1, 2, 5, 10, 20) for v in ("+G-prior", "+G-full") for s in range(runs)]
    if "disc" in sweeps:
        ps = (0.04, 0.1, 0.2, 0.4, 0.6, 0.8, 0.95, 1.0)
        J += [("R", "disc", v, p, s) for p in ps for v in ("+D", "+G+D") for s in range(runs)]
        J += [("P", "disc", v, p, s) for p in ps for v in ("+D", "+G+D") for s in range(runs)]
    if "budget" in sweeps:
        J += [("P", "budget", "Baseline", b, s) for b in (5, 10, 15, 20) for s in range(runs)]
    return J


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweeps", nargs="+", default=["prior", "disc", "budget"])
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--out", default="sensitivity.csv")
    a = ap.parse_args()
    J = jobs(a.sweeps, a.runs)
    rows = []
    with Pool(a.workers, maxtasksperchild=20) as pool:
        for i, r in enumerate(pool.imap_unordered(dispatch, J, chunksize=2)):
            rows.append(r)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(J)}", flush=True)
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("saved", a.out)
