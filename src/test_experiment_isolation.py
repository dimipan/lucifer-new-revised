"""Isolation and study-CLI tests, no Ollama or Gymnasium required."""
from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path
from telemetry_discovery import TelemetryInformationPredictor


ROOT = Path(__file__).resolve().parent


class FakeLLM:
    def __init__(self, response="COLLECT_X"):
        self.response = response
        self.prompts = []

    def invoke(self, message):
        self.prompts.append(message)
        return self.response


class ForbiddenEnv:
    @property
    def sar_robot(self):
        raise AssertionError("The telemetry advisor may not inspect hidden truth")


class StudyControls(unittest.TestCase):
    def test_memory_persists_within_trial_but_not_between_trials(self):
        first_model, second_model = FakeLLM(), FakeLLM()
        first = TelemetryInformationPredictor(seed=0, model="fake", llm=first_model)
        first.reset_episode()
        first.predict([1, 1, 0, 0], ForbiddenEnv())
        first.record_step([1, 1, 0, 0], 0, [1, 1, 1, 0], 1, option=1)
        first.reset_episode()
        first.predict([1, 1, 0, 0], ForbiddenEnv())
        self.assertIn("observed 1 success(es)", first_model.prompts[-1])

        second = TelemetryInformationPredictor(seed=1, model="fake", llm=second_model)
        second.reset_episode()
        second.predict([1, 1, 0, 0], ForbiddenEnv())
        self.assertEqual(second.trial_seed, 1)
        self.assertEqual(second.decisions[0]["decision_number"], 1)
        self.assertEqual(second.decisions[0]["memory_observations"], 0)
        self.assertNotIn("observed 1 success(es)", second_model.prompts[0])
        self.assertEqual(second.feedback, {})

    def test_no_cross_episode_mode_clears_memory(self):
        m = FakeLLM()
        advisor = TelemetryInformationPredictor(seed=0, model="fake", llm=m,
                                                memory_mode="no-cross-episode")
        advisor.reset_episode()
        advisor.predict([1, 1, 0, 0], ForbiddenEnv())
        advisor.record_step([1, 1, 0, 0], 0, [1, 1, 1, 0], 1, option=1)
        self.assertTrue(advisor.feedback)
        advisor.reset_episode()
        self.assertFalse(advisor.feedback)
        advisor.predict([1, 1, 0, 0], ForbiddenEnv())
        self.assertEqual(advisor.decisions[-1]["memory_observations"], 0)

    def test_cli_dry_run_both_conditions(self):
        for condition, args, expected in (
            ("A", [], "condition_A_focused_items-random_real"),
            ("B", ["--labels", "both"], "condition_B_focused_permuted_items-random_real"),
            ("R", [], "condition_R_items-random"),
        ):
            cmd = [sys.executable, str(ROOT / "run_discovery.py"), condition,
                   "--model", "mock:tag", "--runs", "3", "--episodes", "15", "--dry-run", *args]
            done = subprocess.run(cmd, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            self.assertIn(expected, done.stdout)
            self.assertIn("--runs 3 --episodes 15", done.stdout)

    def test_given_protocol_can_use_full_pool_label_permutations(self):
        done = subprocess.run([sys.executable, str(ROOT / "run_discovery.py"), "A",
                               "--labels", "both", "--dry-run"],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("--discovery-prompt protocol26", done.stdout)
        self.assertIn("condition_A_focused_items-random_real", done.stdout)
        self.assertIn("condition_A_focused_permuted_items-random_real", done.stdout)

    def test_random_items_per_trial(self):
        from run_grounding_sweep import trial_items
        draws = [trial_items(seed, "random") for seed in range(40)]
        self.assertEqual(draws, [trial_items(seed, "random") for seed in range(40)])  # reproducible
        for items in draws:
            self.assertEqual(len(set(items)), 3)
            self.assertTrue(all(len(x) == 1 and x.isalpha() and x.isupper() for x in items))
        self.assertGreater(len(set(draws)), 35)                      # trials differ
        self.assertEqual(trial_items(5, "fixed"), ("X", "Y", "Z"))

    def test_apply_items_changes_only_the_correct_action(self):
        import io, contextlib
        from environment_sar import SARrobotEnv
        from run_grounding_sweep import apply_items
        from robot_utils import InformationCollectionActions as ICA
        with contextlib.redirect_stdout(io.StringIO()):
            env = SARrobotEnv(grid_rows=5, grid_cols=5, info_number_needed=3,
                              sparse_reward=False, reward_shaping=False, attention=True,
                              hierarchical=True, max_steps=50, max_info_location_actions=10)
        robot = env.sar_robot if hasattr(env, "sar_robot") else env
        positions = [tuple(l.position) for l in robot.info_system.info_locations]
        apply_items(env, ("Q", "B", "M"))
        info = robot.info_system
        self.assertEqual([tuple(l.position) for l in info.info_locations], positions)
        self.assertFalse(info.collect_info("X", list(positions[0])))     # old item no longer works
        self.assertTrue(info.collect_info("Q", list(positions[0])))
        self.assertFalse(info.collect_info("M", list(positions[1])))     # order still enforced
        self.assertTrue(info.collect_info("B", list(positions[1])))
        info.reset_episode()                                             # survives episode reset
        self.assertTrue(info.collect_info("Q", list(positions[0])))
        self.assertIn("COLLECT_Q", ICA.__members__)

    def test_unknown_protocol_prompt_never_contains_trial_items(self):
        from telemetry_discovery import TelemetryInformationPredictor
        seen = []
        class Spy:
            def invoke(self, prompt):
                seen.append(prompt)
                return "COLLECT_A"
        advisor = TelemetryInformationPredictor(llm=Spy(), prompt_style="focused",
                                                protocol_mode="unknown", protocol_items=("Q", "B", "M"))
        advisor.reset_episode()
        advisor.predict([1, 1, 0, 0], ForbiddenEnv())
        self.assertIn("UNKNOWN COLLECTION PROTOCOL", seen[-1])
        self.assertNotIn("choose COLLECT_Q", seen[-1])
        given = TelemetryInformationPredictor(llm=Spy(), prompt_style="focused",
                                              protocol_mode="given", protocol_items=("Q", "B", "M"))
        given.reset_episode()
        given.predict([1, 1, 0, 0], ForbiddenEnv())
        self.assertIn("choose COLLECT_Q", seen[-1])
        self.assertIn("choose COLLECT_M", seen[-1])

    def test_historical_prompt_remains_separate(self):
        done = subprocess.run([sys.executable, str(ROOT / "run_discovery.py"), "A-historical",
                               "--labels", "native", "--dry-run"],
                              capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr)
        self.assertIn("--discovery-prompt legacy", done.stdout)



if __name__ == "__main__":
    unittest.main()
