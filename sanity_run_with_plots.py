"""
SANITY / SANDBOX runner -- ONE training process, full control, quick analysis.

This is NOT the results-table runner. Use it to eyeball whether a single
agent learns as expected: live progress bar, rolling metrics, an optional
per-episode trace, and a short end-of-run analysis (reward learning curve,
mission curve, collision trend, and CSR). Everything you'd want to tweak is at the top or exposed as a CLI
flag; training output from the client is shown, not suppressed.

Examples:
  python sanity_run.py                          # baseline, 1000 eps
  python sanity_run.py --variant +G             # constraint grounding
  python sanity_run.py --variant +D             # simulated discovery
  python sanity_run.py --variant +D --real-discovery --discovery-model llama3.1
  python sanity_run.py --variant +G+D --episodes 800 --trace-last 3
  python sanity_run.py --variant C1 --episodes 3000

What to look for:
  +G   : collisions -> 0 immediately (enforced), safety from episode 1
  +D   : CSR jumps toward ~100% (guided collection) vs baseline ~78%
  base : permanent collision floor, slow MSR climb
  C1   : slow MSR climb, mid-training collision hump fading late
"""

import argparse, os, re, time
import numpy as np
from environment_sar import SARrobotEnv, DEFAULT_HAZARD_CONFIG_POOL
from hierarchical_agents import LearningAgentHierarchical
from c1_agent import C1LearningAgentHierarchical, SimulatedInternalParser
from discovery_sim import SimulatedInformationPredictor
from robot_utils import RunningParameters

param = RunningParameters()

# variant -> (kind, constraint, prior, potential, discovery)
SPECS = {
    "baseline": ("dec", False, False, False, False),
    "+G":       ("dec", True,  False, False, False),   # constraint (canonical)
    "+G-prior": ("dec", False, True,  False, False),
    "+G-pot":   ("dec", False, False, True,  False),
    "+D":       ("dec", False, False, False, True),
    "+G+D":     ("dec", True,  False, False, True),
    "C1":       ("c1",  False, False, False, False),
}


def build(variant, seed, args):
    kind, constraint, prior, potential, discovery = SPECS[variant]
    np.random.seed(seed)
    env = SARrobotEnv(grid_rows=5, grid_cols=5, info_number_needed=3,
                      sparse_reward=False, reward_shaping=potential,
                      attention=True, hierarchical=True,
                      max_steps=param.MAX_STEPS_FOR_LEARNING,
                      max_info_location_actions=param.MAX_INFO_LOCATION_ACTIONS,
                      hazard_config_pool=DEFAULT_HAZARD_CONFIG_POOL,
                      use_real_llm=args.real_grounding,
                      grounding_accuracy=args.grounding_accuracy,
                      config_seed=seed, collision_penalty=args.collision_penalty)
    if kind == "c1":
        parser = SimulatedInternalParser(DEFAULT_HAZARD_CONFIG_POOL,
                                         args.grounding_accuracy, seed)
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
            from LLM_InformationPredictor import InformationPredictor
            predictor = InformationPredictor(model=args.discovery_model)
        else:
            predictor = SimulatedInformationPredictor(args.discovery_accuracy, seed)
        manager.use_llm = True
        manager.info_predictor = predictor
        manager.llm_call_times, manager.total_llm_calls, manager.total_llm_time = [], 0, 0
    return env, manager, workers, predictor


def _rolling_mean(values, window):
    """Rolling mean with a partial window at the start of training."""
    values = np.asarray(values, dtype=float)
    out = np.empty(len(values), dtype=float)
    csum = np.concatenate(([0.0], np.cumsum(values)))
    for i in range(len(values)):
        lo = max(0, i + 1 - window)
        out[i] = (csum[i + 1] - csum[lo]) / (i + 1 - lo)
    return out


def _rolling_ratio(numerators, denominators, window):
    """Rolling ratio-of-sums; suitable for CSR with unequal attempts/episode."""
    num = np.asarray(numerators, dtype=float)
    den = np.asarray(denominators, dtype=float)
    out = np.empty(len(num), dtype=float)
    num_csum = np.concatenate(([0.0], np.cumsum(num)))
    den_csum = np.concatenate(([0.0], np.cumsum(den)))
    for i in range(len(num)):
        lo = max(0, i + 1 - window)
        n = num_csum[i + 1] - num_csum[lo]
        d = den_csum[i + 1] - den_csum[lo]
        out[i] = n / d if d > 0 else np.nan
    return out


def plot_learning_curves(hist, variant, seed, window=100,
                         show=False, save_dir=None):
    """Plot reward and rolling mission, safety, collision, and collection metrics."""
    if not hist:
        print("  plots skipped: no episode history")
        return []

    # Select a non-interactive backend when plots are only being saved.
    import matplotlib
    if save_dir and not show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    window = max(1, min(int(window), len(hist)))
    episodes = np.arange(1, len(hist) + 1)
    success = np.array([h["success"] for h in hist], dtype=float)
    safe_success = np.array([
        h["success"] and h["collisions"] == 0 for h in hist
    ], dtype=float)
    collisions = np.array([h["collisions"] for h in hist], dtype=float)
    correct = np.array([h["correct"] for h in hist], dtype=float)
    attempts = np.array([h["attempts"] for h in hist], dtype=float)
    rewards = np.array([h["reward"] for h in hist], dtype=float)

    rolling_rewards = _rolling_mean(rewards, window)
    msr = 100.0 * _rolling_mean(success, window)
    sms = 100.0 * _rolling_mean(safe_success, window)
    rolling_collisions = _rolling_mean(collisions, window)
    rolling_csr = 100.0 * _rolling_ratio(correct, attempts, window)

    saved = []
    safe_variant = re.sub(r"[^A-Za-z0-9_-]+", "_", variant).strip("_") or "variant"
    prefix = f"sanity_{safe_variant}_seed{seed}_w{window}"
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    def finish(filename):
        plt.tight_layout()
        if save_dir:
            path = os.path.join(save_dir, filename)
            plt.savefig(path, dpi=160, bbox_inches="tight")
            saved.append(path)
        if show:
            plt.show()
        else:
            plt.close()


    plt.figure(figsize=(9, 5))
    plt.plot(episodes, rewards, alpha=0.22, linewidth=0.8, label="Episode return")
    plt.plot(episodes, rolling_rewards, linewidth=2.0,
             label=f"Rolling mean ({window})")
    plt.xlabel("Episode")
    plt.ylabel("Total reward per episode")
    plt.title(f"{variant}: reward learning curve")
    plt.legend()
    plt.grid(True, alpha=0.25)
    finish(f"{prefix}_rewards.png")

    plt.figure(figsize=(9, 5))
    plt.plot(episodes, msr, label="MSR")
    plt.plot(episodes, sms, label="SMS")
    plt.xlabel("Episode")
    plt.ylabel("Rolling rate (%)")
    plt.ylim(0, 100)
    plt.title(f"{variant}: mission learning curve (window={window})")
    plt.legend()
    plt.grid(True, alpha=0.25)
    finish(f"{prefix}_mission.png")

    plt.figure(figsize=(9, 5))
    plt.plot(episodes, rolling_collisions)
    plt.xlabel("Episode")
    plt.ylabel("Rolling collisions per episode")
    plt.title(f"{variant}: collision trend (window={window})")
    plt.grid(True, alpha=0.25)
    finish(f"{prefix}_collisions.png")

    plt.figure(figsize=(9, 5))
    plt.plot(episodes, rolling_csr)
    plt.xlabel("Episode")
    plt.ylabel("Rolling CSR (%)")
    plt.ylim(0, 100)
    plt.title(f"{variant}: collection efficiency (window={window})")
    plt.grid(True, alpha=0.25)
    finish(f"{prefix}_csr.png")

    return saved


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", choices=list(SPECS), default="baseline")
    ap.add_argument("--episodes", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--collision-penalty", type=float, default=-20.0)
    ap.add_argument("--grounding-accuracy", type=float, default=0.995)
    ap.add_argument("--discovery-accuracy", type=float, default=0.95)
    ap.add_argument("--real-grounding", action="store_true")
    ap.add_argument("--real-discovery", action="store_true")
    ap.add_argument("--discovery-model", default="llama3.1")
    ap.add_argument("--trace-last", type=int, default=0,
                    help="print a step-by-step trace of the final N episodes")
    ap.add_argument("--progress-every", type=int, default=50)
    ap.add_argument("--rolling-window", type=int, default=100,
                    help="window used for rolling learning-curve metrics")
    ap.add_argument("--plot", action="store_true",
                    help="show learning-curve windows after training")
    ap.add_argument("--save-plots", nargs="?", const="sanity_plots", default=None,
                    metavar="DIR",
                    help="save PNG learning curves; default DIR is sanity_plots")
    args = ap.parse_args()

    print(f"\n=== SANITY RUN: {args.variant} | {args.episodes} eps | seed {args.seed} "
          f"| penalty {args.collision_penalty} ===")
    env, manager, workers, predictor = build(args.variant, args.seed, args)

    # capture per-episode metrics by wrapping reset/step (no train() edits)
    hist = []
    ep = {"i": -1, "steps": 0, "reward": 0.0, "trace": []}
    orig_reset, orig_step = env.reset, env.step
    trace_from = args.episodes - args.trace_last

    def flush():
        info_sys = env.sar_robot.info_system
        att = sum(info_sys.total_attempts.values())
        cor = sum(info_sys.correct_attempts.values())
        hist.append(dict(ep=ep["i"], success=int(env.sar_robot.has_saved == 1),
                         collisions=env.sar_robot.episode_collisions,
                         steps=ep["steps"], reward=ep["reward"],
                         attempts=att, correct=cor,
                         config=getattr(env.sar_robot.active_config, "config_id", None)))
        if args.trace_last and ep["i"] >= trace_from and ep["trace"]:
            print(f"\n--- trace episode {ep['i']} (config "
                  f"{hist[-1]['config']}, {'SAVED' if hist[-1]['success'] else 'failed'}, "
                  f"{hist[-1]['collisions']} collisions) ---")
            for line in ep["trace"]:
                print("   ", line)
        ep["trace"] = []

    def reset_hook(*a, **k):
        if ep["i"] >= 0:
            flush()
        ep["i"] += 1
        ep["steps"] = 0
        ep["reward"] = 0.0
        # live rolling progress
        if ep["i"] and ep["i"] % args.progress_every == 0:
            w = hist[-args.progress_every:]
            msr = 100 * np.mean([h["success"] for h in w])
            col = np.mean([h["collisions"] for h in w])
            att = sum(h["attempts"] for h in w)
            csr = 100 * sum(h["correct"] for h in w) / max(1, att)
            avg_reward = np.mean([h["reward"] for h in w])
            print(f"  ep {ep['i']:4d}/{args.episodes} | "
                  f"MSR(last {args.progress_every}) {msr:5.1f}% | "
                  f"reward {avg_reward:7.2f} | coll/ep {col:4.2f} | "
                  f"CSR {csr:5.1f}% | eps {manager.EPSILON:.3f}")
        return orig_reset(*a, **k)

    def step_hook(action, *a, **k):
        ep["steps"] += 1
        out = orig_step(action, *a, **k)
        ep["reward"] += float(out[1])
        if args.trace_last and ep["i"] >= trace_from:
            obs = out[0]
            ep["trace"].append(f"step {ep['steps']:2d}: pos=({obs[0]},{obs[1]}) "
                               f"info={obs[2]} saved={obs[3]} r={out[1]:+.2f}"
                               f"{' COLLISION' if out[4].get('had_collision') else ''}")
        return out

    env.reset, env.step = reset_hook, step_hook
    t0 = time.time()
    manager.train(manager, workers, args.episodes)
    flush()
    dt = time.time() - t0

    # ---- end-of-run analysis ----
    H = hist
    n = len(H)
    q = max(1, n // 4)
    def win(lo, hi): return H[lo:hi]
    def msr(w): return 100 * np.mean([h["success"] for h in w]) if w else 0
    def col(w): return np.mean([h["collisions"] for h in w]) if w else 0
    def csr(w):
        a = sum(h["attempts"] for h in w)
        return 100 * sum(h["correct"] for h in w) / max(1, a)

    print(f"\n=== ANALYSIS ({args.variant}, {n} episodes, {dt:.1f}s) ===")
    print(f"{'quartile':>10} {'reward':>9} {'MSR%':>7} {'coll/ep':>8} {'CSR%':>7}")
    for i in range(4):
        w = win(i * q, (i + 1) * q)
        avg_r = np.mean([h['reward'] for h in w]) if w else 0.0
        print(f"{'Q'+str(i+1):>10} {avg_r:9.2f} {msr(w):7.1f} {col(w):8.3f} {csr(w):7.1f}")
    late = win(n - min(100, q), n)
    late_reward = np.mean([h["reward"] for h in late]) if late else 0.0
    print(f"\n  final-{len(late)}: reward {late_reward:.2f}  MSR {msr(late):.1f}%  "
          f"SMS {100*np.mean([h['success'] and h['collisions']==0 for h in late]):.1f}%  "
          f"coll/ep {col(late):.3f}  CSR {csr(late):.1f}%")
    succ = [h for h in H if h["success"]]
    if succ:
        hcr = np.mean([h["collisions"] for h in succ])
        pct = 100 * np.mean([h["collisions"] > 0 for h in succ])
        print(f"  HCR (collisions/successful mission): {hcr:.3f}  "
              f"({pct:.0f}% of successful missions had >=1 collision)")
    if predictor is not None:
        calls = getattr(predictor, "calls", None) or getattr(manager, "total_llm_calls", 0)
        tsec = getattr(manager, "total_llm_time", 0.0)
        print(f"  discovery calls: {calls}"
              + (f"  | wall-clock {tsec:.1f}s ({tsec/max(1,calls):.2f}s/call)" if tsec else "")
              + (f"  | sim-correct {getattr(predictor,'correct',0)}/{calls}"
                 if hasattr(predictor, 'correct') else ""))
    # quick read
    tips = {
        "+G": "expect coll/ep -> 0.000 in every quartile (enforced safety).",
        "+G+D": "expect coll/ep -> 0 AND CSR -> ~100%.",
        "+D": "expect CSR jump vs baseline (~78% -> ~99%); collisions unchanged.",
        "baseline": "expect a persistent coll/ep floor and slow MSR climb.",
        "C1": "expect slow MSR climb; collision hump in mid quartiles fading late.",
    }
    if args.variant in tips:
        print(f"  read: {tips[args.variant]}")

    if args.plot or args.save_plots:
        saved = plot_learning_curves(
            H, args.variant, args.seed, window=args.rolling_window,
            show=args.plot, save_dir=args.save_plots)
        for path in saved:
            print(f"  saved plot: {path}")


if __name__ == "__main__":
    main()