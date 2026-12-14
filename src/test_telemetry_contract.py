"""No-LLM contract tests for feedback-only Discovery."""
import unittest

from telemetry_discovery import (PROMPT, ALL_ACTIONS, EliminationRuleAdvisor,
                                 TelemetryInformationPredictor)
from robot_utils import InformationCollectionActions


class FakeLLM:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.prompts = []

    def invoke(self, text):
        self.prompts.append(text)
        return next(self.responses)


class ForbiddenEnvironment:
    @property
    def sar_robot(self):
        raise AssertionError("The advisor must never inspect the environment's hidden truth")


class TelemetryContractTests(unittest.TestCase):
    def test_prompt_has_no_scripted_order(self):
        self.assertNotIn("X → Y → Z", PROMPT)
        self.assertNotIn("If collected_info_count=0", PROMPT)
        self.assertNotIn("collection_order", PROMPT)
        # The prompt must not steer the model towards or away from any ordering.
        self.assertNotIn("alphabetical", PROMPT.lower())

    def test_only_execution_feedback_enters_memory(self):
        llm = FakeLLM(["COLLECT_X", "COLLECT_X"])
        predictor = TelemetryInformationPredictor(model="fake", llm=llm)
        predictor.reset_episode()
        self.assertEqual(predictor.predict([1, 1, 0, 0], ForbiddenEnvironment()),
                         ("COLLECT_X", None))
        self.assertFalse(predictor.feedback)
        predictor.record_step([1, 1, 0, 0], 0, [1, 1, 1, 0], 9, option=1)
        self.assertEqual(predictor.feedback[(0, 1, 1, "COLLECT_X")], [1, 0])
        self.assertTrue(predictor.decisions[0]["success"])
        predictor.reset_episode()
        predictor.predict([1, 1, 0, 0], ForbiddenEnvironment())
        self.assertIn("observed 1 success(es)", llm.prompts[-1])

    def test_failed_executed_attempt_and_no_memory_control(self):
        llm = FakeLLM(["COLLECT_Y"])
        predictor = TelemetryInformationPredictor(model="fake", memory_mode="no-cross-episode", llm=llm)
        predictor.reset_episode()
        predictor.record_step([1, 1, 0, 0], 1, [1, 1, 0, 0], -1, option=1)
        self.assertEqual(predictor.feedback[(0, 1, 1, "COLLECT_Y")], [0, 1])
        predictor.reset_episode()
        predictor.predict([1, 1, 0, 0], ForbiddenEnvironment())
        self.assertIn("No cross-episode memory supplied", llm.prompts[-1])
        self.assertNotIn("observed 1 failure(s)", llm.prompts[-1])

    def test_tolerant_parsing_matches_historical_predictor(self):
        llm = FakeLLM(["I think COLLECT_X.", "<think>maybe COLLECT_Y</think>collect_z",
                       "COLLECT_X or COLLECT_Y", ""])
        predictor = TelemetryInformationPredictor(model="fake", llm=llm)
        predictor.reset_episode()
        got = [predictor.predict([1, 1, 0, 0], ForbiddenEnvironment())[0] for _ in range(4)]
        self.assertEqual(got, ["COLLECT_X", "COLLECT_Z", "NONE", "NONE"])
        self.assertEqual(predictor.invalid_predictions, 2)
        self.assertEqual(predictor.nonstrict_predictions, 2)

    def test_label_permutation_round_trip(self):
        seen = set()
        for seed in range(40):
            llm = FakeLLM(["COLLECT_X"] * 2)
            predictor = TelemetryInformationPredictor(model="fake", llm=llm,
                                                      label_scheme="permuted", seed=seed)
            self.assertEqual(len(predictor.permutation), 26)
            self.assertEqual(set(predictor.permutation), set(a.split("_", 1)[1] for a in ALL_ACTIONS))
            self.assertEqual(set(predictor.permutation.values()), set(predictor.permutation))
            predictor.reset_episode()
            real, _ = predictor.predict([1, 1, 0, 0], ForbiddenEnvironment())
            self.assertIn(real, ALL_ACTIONS)
            seen.add(real)
            index = InformationCollectionActions[real].value
            predictor.record_step([1, 1, 0, 0], index, [1, 1, 0, 0], -1, option=1)
            predictor.predict([1, 1, 0, 0], ForbiddenEnvironment())
            self.assertIn("action=COLLECT_X: observed 0 success(es), 1 failure(s)", llm.prompts[-1])
            self.assertEqual(predictor.decisions[-1]["evidence_failed"], [real])
        self.assertGreater(len(seen), 15)  # full-pool, not X/Y/Z-only permutation

    def test_all_26_actions_accepted_and_in_prompt(self):
        llm = FakeLLM(list(ALL_ACTIONS))
        advisor = TelemetryInformationPredictor(model="fake", llm=llm, prompt_style="focused")
        advisor.reset_episode()
        results = [advisor.predict([1, 1, 0, 0], ForbiddenEnvironment())[0]
                   for _ in ALL_ACTIONS]
        self.assertEqual(tuple(results), ALL_ACTIONS)
        for action in ALL_ACTIONS:
            self.assertIn(action, llm.prompts[0])
        self.assertEqual(advisor.invalid_predictions, 0)
        self.assertEqual(advisor.decisions[-1]["choice_set_size"], 26)

    def test_given_protocol_shows_permuted_correct_order(self):
        llm = FakeLLM(["COLLECT_A"])
        advisor = TelemetryInformationPredictor(model="fake", llm=llm,
                                                label_scheme="permuted", seed=4,
                                                protocol_mode="given")
        advisor.reset_episode()
        advisor.predict([1, 1, 0, 0], ForbiddenEnvironment())
        prompt = llm.prompts[0]
        for count, action in enumerate(["COLLECT_X", "COLLECT_Y", "COLLECT_Z"]):
            shown = advisor._show(action)
            self.assertIn(f"choose {shown}", prompt)
        self.assertIn("all 26", prompt)

    def test_elimination_rule_never_repeats_a_shown_failure(self):
        for scheme in ("native", "permuted"):
            advisor = EliminationRuleAdvisor(label_scheme=scheme, seed=3)
            advisor.reset_episode()
            truth, tried = "COLLECT_Z", []
            for _ in range(26):
                real, _ = advisor.predict([1, 1, 0, 0], ForbiddenEnvironment())
                self.assertNotIn(real, tried)
                tried.append(real)
                index = InformationCollectionActions[real].value
                ok = real == truth
                advisor.record_step([1, 1, 0, 0], index, [1, 1, int(ok), 0], 10 if ok else -1, option=1)
                if ok:
                    break
            self.assertIn(truth, tried)
            advisor.reset_episode()
            self.assertEqual(advisor.predict([1, 1, 0, 0], ForbiddenEnvironment())[0], truth)


if __name__ == "__main__":
    unittest.main()
