"""Planner client on the SAME Discovery service as the RL runs (v5.3).

The A* planner itself is unchanged (planner_agent.AStarPlanner: A* navigation,
grounding as a hazard constraint, random 26-action query order without
Discovery). Only its Discovery adapter is replaced so that it consumes the
telemetry Discovery service used by the RL client:

  * same trial items: three distinct letters per trial from all 26, drawn by
    run_grounding_sweep.trial_items(seed, "random"), applied with apply_items;
  * same prompts (focused v5.3), same conditions A (protocol given) and
    B (feedback only), same no-LLM elimination rule;
  * same feedback path: the outcome is read from the observable collected
    count after env.step, never from the item labels;
  * memory persists across the episodes of one trial and is discarded between
    trials (one predictor per trial).

The planner is non-learning: each episode is one planned attempt. A trial is
N episodes with the same items; Discovery's cross-episode memory is what can
change between episodes.

Per-visit budget and stop rule (both arms): at most max_info_location_actions
queries per visit, as for the RL client; once a point fails, no further
queries this episode (order is enforced, so later points cannot succeed).
The original planner kept querying at later points in states where no action
can work; this inflated wrong-query counts and wrote impossible states into
Discovery memory.

Planner-side fallback (disclosed): if the service returns an invalid answer or
an action already tried during this visit, the planner executes a random
untried action from the full 26-action pool instead (the original adapter used
a six-type shortlist, now retired). Fallbacks are counted per trial; query
accuracy is computed on the service's recommendations, not on fallbacks.

Usage:
  python run_planner_discovery.py --condition R
  python run_planner_discovery.py --condition A --model gemma2:latest
  python run_planner_discovery.py --condition B --model gemma2:latest
  python run_planner_discovery.py --condition B --advisor rule
  python run_planner_discovery.py --condition B --model gemma2:latest --memory no-cross-episode --runs 10
"""

import argparse, contextlib, csv, io, json, random, time
from pathlib import Path
import numpy as np

from environment_sar import SARrobotEnv, DEFAULT_HAZARD_CONFIG_POOL
from planner_agent import AStarPlanner
from robot_utils import RunningParameters, RobotOption, InformationCollectionActions as ICA
from run_grounding_sweep import trial_items, apply_items

param = RunningParameters()
ALL_LETTERS = [a.name.replace("COLLECT_", "") for a in ICA]
INFO_OPTION = RobotOption.INFORMATION_COLLECTION.value


class TelemetryPlanner(AStarPlanner):
    """AStarPlanner whose Discovery queries go through the telemetry service."""

    def __init__(self, env, rng, items):
        super().__init__(env, query_strategy="random")
        self.rng = rng
        self.items = items                  # scoring only, never shown to the service
        self.log = []                       # one row per service recommendation
        self.fallbacks = 0
        self.allow_fallback = True          # sensitivity sweep disables it (repeats are executed)
        self.episode_index = -1

    def _run_episode(self, llm_predictor, use_grounding, use_discovery, verbose):
        self.episode_index += 1
        self._failed_point = False
        if use_discovery and llm_predictor is not None:
            llm_predictor.reset_episode()
        return super()._run_episode(llm_predictor, use_grounding, use_discovery, verbose)

    def _query_at_location(self, location, llm_predictor, use_discovery, verbose,
                           collect_trace=False, episode_trajectory=None):
        """One visit to a collection point, with or without Discovery.

        Both arms obey the same per-visit query budget as the RL client
        (env max_info_location_actions), and once a point's item is not
        collected the planner stops querying for the rest of the episode
        (items must be collected in order, so later points cannot succeed).
        Without Discovery the planner queries in a fresh random order over
        all 26 actions, exactly as before.
        """
        robot = self.env.sar_robot
        trace = {"query_attempts": [], "llm_calls": 0, "llm_correct": 0}
        if self._failed_point:
            return 0, 0, False, trace
        discovery = bool(use_discovery and llm_predictor)
        order = self._random_query_order() if not discovery else None
        tried = set()
        budget = int(robot.max_info_location_actions)
        for attempt in range(budget):
            row, col = map(int, robot.robot_pos)
            count = int(robot.info_system.get_collected_info_count())
            state = np.array([row, col, count, int(robot.has_saved)])
            rec, correct, fallback = None, False, False
            if discovery:
                rec, _ = llm_predictor.predict(state, self.env)
                letter = rec.replace("COLLECT_", "") if rec != "NONE" else None
                correct = letter is not None and count < 3 and letter == self.items[count]
                fallback = letter is None or (letter in tried and self.allow_fallback)
                if fallback:
                    self.fallbacks += 1
                    letter = self.rng.choice([x for x in ALL_LETTERS if x not in tried])
                trace["llm_calls"] += 1
                trace["llm_correct"] += int(correct)
            else:
                letter = order[attempt]
            tried.add(letter)
            obs, reward, done, _, info = self.env.step(self._info_type_to_action(letter))
            new_count = int(robot.info_system.get_collected_info_count())
            success = new_count > count
            if discovery:
                # Same feedback path as the RL client: observable count change only.
                llm_predictor.record_step(state, ICA["COLLECT_" + letter].value,
                                          np.array([row, col, new_count, int(robot.has_saved)]),
                                          reward, option=INFO_OPTION)
                self.log.append(dict(episode=self.episode_index, stage=count, row=row, col=col,
                                     recommendation=rec, executed_action="COLLECT_" + letter,
                                     fallback=int(fallback), correct=int(correct), success=int(success)))
            trace["query_attempts"].append(dict(query_type=letter, llm_prediction=rec,
                                                llm_correct=correct, reward=reward, success=success))
            if success:
                return reward, attempt + 1, True, trace
        self._failed_point = True
        return 0, budget, False, trace


def make_env(seed, budget):
    return SARrobotEnv(grid_rows=5, grid_cols=5, info_number_needed=3,
                       sparse_reward=False, reward_shaping=False,
                       attention=False, hierarchical=False,
                       max_steps=param.MAX_STEPS_FOR_PLANNING,
                       max_info_location_actions=budget,
                       hazard_config_pool=DEFAULT_HAZARD_CONFIG_POOL,
                       use_real_llm=True, grounding_accuracy=1.0,
                       config_seed=seed, collision_penalty=-20.0)


def make_advisor(args, seed, items):
    from telemetry_discovery import TelemetryInformationPredictor, EliminationRuleAdvisor
    if args.advisor == "rule":
        return EliminationRuleAdvisor(memory_mode=args.memory, seed=seed,
                                      prompt_style="focused", protocol_items=items)
    return TelemetryInformationPredictor(
        model=args.model, memory_mode=args.memory, seed=seed, prompt_style="focused",
        protocol_mode="given" if args.condition == "A" else "unknown", protocol_items=items)


def run_trial(variant, seed, args, trace_dir):
    use_g = variant in ("+G", "+G+D")
    use_d = variant in ("+D", "+G+D")
    items = trial_items(seed, "random")
    random.seed(1_000_003 * seed + 77)          # planner's random query order (no Discovery)
    np.random.seed(seed * 7919 + 13)
    sink = io.StringIO()
    with contextlib.redirect_stdout(sink), contextlib.redirect_stderr(sink):
        env = make_env(seed, args.info_budget)
        apply_items(env, items)
        planner = TelemetryPlanner(env, random.Random(7919 * seed + 3), items)
        advisor = make_advisor(args, seed, items) if use_d else None
        t0 = time.perf_counter()
        _, steps, metrics = planner.evaluate(n_episodes=args.episodes, llm_predictor=advisor,
                                             use_grounding=use_g, use_discovery=use_d)
        wall = time.perf_counter() - t0
    if advisor is not None and trace_dir is not None:
        with open(trace_dir / f"{variant.replace('+', 'plus')}_seed{seed:03d}.jsonl", "w") as f:
            for d in advisor.decisions:
                f.write(json.dumps(d) + "\n")
    eps = []
    for ep, m in enumerate(metrics):
        succ = float(m["mission_success_rate"]) >= 100
        eps.append(dict(variant=variant, run=seed, episode=ep, success=int(succ),
                        safe_success=int(float(m["mission_success_no_collisions_rate"]) >= 100),
                        collided=int(succ and float(m["collision_rate_in_successful_episodes"]) > 0),
                        acquired=int(float(m["info_collection_success_rate"]) >= 100),
                        collected=int(round(float(m["info_collection_success_rate"]) * 3 / 100)),
                        query_attempts=int(m["total_query_attempts"]), steps=int(m["average_steps_per_episode"])))
    log = planner.log
    run = dict(variant=variant, run=seed, items="".join(items), episodes=len(eps),
               MSR=100 * np.mean([e["success"] for e in eps]),
               SMS=100 * np.mean([e["safe_success"] for e in eps]),
               HCR_pct=100 * np.mean([e["collided"] for e in eps if e["success"]] or [0]),
               acquisition_pct=100 * np.mean([e["acquired"] for e in eps]),
               queries_per_episode=np.mean([e["query_attempts"] for e in eps]),
               wrong_queries=sum(e["query_attempts"] - e["collected"] for e in eps),
               steps_success=np.mean([e["steps"] for e in eps if e["success"]] or [np.nan]),
               advisor_calls=len(log),
               query_accuracy=(100 * np.mean([r["correct"] for r in log]) if log else np.nan),
               fallbacks=planner.fallbacks,
               invalid=sum(r["recommendation"] == "NONE" for r in log),
               seconds=round(wall, 1))
    return run, eps, log


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", choices=["R", "A", "B"], required=True)
    ap.add_argument("--advisor", choices=["real", "rule"], default="real")
    ap.add_argument("--model", default="gemma2:latest")
    ap.add_argument("--memory", choices=["memory", "no-cross-episode"], default="memory")
    ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--episodes", type=int, default=40)
    ap.add_argument("--info-budget", type=int, default=10)
    ap.add_argument("--variants", nargs="+", default=None)
    ap.add_argument("--out-root", type=Path, default=Path("planner_discovery_results"))
    args = ap.parse_args()
    if args.condition == "R":
        variants = args.variants or ["Baseline", "+G"]
        tag = "condition_R"
    else:
        variants = args.variants or (["+D"] if args.memory == "no-cross-episode" else ["+D", "+G+D"])
        who = "rule" if args.advisor == "rule" else args.model.replace(":", "_")
        tag = f"condition_{args.condition}_{who}" + ("_no_cross_episode" if args.memory != "memory" else "")
    out = args.out_root / tag
    (out / "traces").mkdir(parents=True, exist_ok=True)
    manifest = dict(client="A* planner", discovery_service="telemetry v5.3 focused", condition=args.condition,
                    advisor=args.advisor, model=(None if args.advisor == "rule" or args.condition == "R" else args.model),
                    memory=args.memory, runs=args.runs, episodes=args.episodes, info_budget=args.info_budget,
                    variants=variants, items="random per trial (run_grounding_sweep.trial_items)",
                    trial_items={s: "".join(trial_items(s, "random")) for s in range(args.runs)})
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    runs, episodes, decisions = [], [], []
    for v in variants:
        for seed in range(args.runs):
            ckpt = out / "checkpoints" / f"{v.replace('+', 'plus')}_seed{seed:03d}.json"
            if ckpt.exists():                       # resume: finished trials are not rerun
                saved = json.loads(ckpt.read_text()); r, e, log = saved["run"], saved["episodes"], saved["decisions"]
            else:
                r, e, log = run_trial(v, seed, args, out / "traces" if args.condition != "R" else None)
                ckpt.parent.mkdir(exist_ok=True)
                ckpt.write_text(json.dumps(dict(run=r, episodes=e, decisions=log), default=float))
            runs.append(r); episodes += e
            decisions += [dict(variant=v, run=seed, **d) for d in log]
            print(f"{tag} {v:8s} seed {seed:2d} items {r['items']}  MSR {r['MSR']:5.1f}  acq {r['acquisition_pct']:5.1f}  "
                  f"QA {r['query_accuracy']:5.1f}  calls {r['advisor_calls']:4d}  fallbacks {r['fallbacks']:3d}  {r['seconds']:.0f}s",
                  flush=True)
    for name, rows in (("planner_runs.csv", runs), ("planner_episodes.csv", episodes), ("planner_decisions.csv", decisions)):
        if rows:
            with open(out / name, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print(f"\n{tag}: per-variant mean ± sd over {args.runs} trials")
    for v in variants:
        R = [r for r in runs if r["variant"] == v]
        f = lambda k: f"{np.nanmean([r[k] for r in R]):6.2f} ± {np.nanstd([r[k] for r in R]):5.2f}"
        print(f"  {v:8s} MSR {f('MSR')}  SMS {f('SMS')}  acq {f('acquisition_pct')}  "
              f"QA {f('query_accuracy')}  wrong/trial {f('wrong_queries')}  fallbacks {f('fallbacks')}")
    print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
