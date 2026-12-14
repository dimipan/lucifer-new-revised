"""Passive telemetry wrapper for the unmodified historical Discovery predictor.

The historical prompt and its pre-execution hidden-truth correctness check are
*deliberately retained* for publication reproducibility. This wrapper never
changes its prompt, output, advice, or recorded memory; it only adds a trace
of the recommendation and the outcome observed after the action executes.

Unlike the feedback-only condition B, historical condition A uses oracle
correctness inside its own implementation. The behavioural audit makes that
limitation explicit rather than concealing it.
"""
from __future__ import annotations

import time
from robot_utils import RobotOption, _get_action_name


class AuditedLegacyPredictor:
    feedback_only = False

    def __init__(self, model: str = "llama3.1", seed: int = 0):
        from LLM_InformationPredictor import InformationPredictor
        self.impl = InformationPredictor(model=model)
        self.seed = int(seed)
        self.episode = -1
        self.decisions = []
        self._pending = None

    def __getattr__(self, name):
        return getattr(self.impl, name)

    def reset_episode(self):
        self.episode += 1
        self._pending = None
        self.impl.reset_episode()

    def predict(self, state, env, trajectory=None):
        row, col, stage, saved = map(int, state[:4])
        memory_before = self.impl.format_memory_text()
        trajectory_before = self.impl.format_trajectory(trajectory)
        start = time.perf_counter()
        recommendation, oracle_correct = self.impl.predict(state, env, trajectory=trajectory)
        duration = time.perf_counter() - start
        name = recommendation.strip()
        decision = dict(
            trial_seed=self.seed, episode=self.episode,
            decision_number=len(self.decisions) + 1,
            row=row, col=col, collected_before=stage, has_saved=saved,
            prompt_mode="legacy", label_scheme="native",
            recommendation=name, shown_recommendation=name,
            memory_observations=None,
            prompt_memory=memory_before, prompt_trajectory=trajectory_before,
            # Present in the old predictor; absent from the new B advisor.
            prestep_oracle_correct=bool(oracle_correct),
            raw_prediction=None, duration_s=round(duration, 6),
            strict_format=name in ("COLLECT_X", "COLLECT_Y", "COLLECT_Z"),
            evidence_success=[], evidence_failed=[],
            executed=False, success=None,
        )
        self.decisions.append(decision)
        self._pending = decision
        return recommendation, oracle_correct

    def record_attempt(self, location, info_type, success, **kwargs):
        return self.impl.record_attempt(location, info_type, success)

    def record_step(self, state, action, next_state, reward, option=None):
        # Do not change the legacy predictor's history or memory behaviour.
        self.impl.record_step(state, action, next_state, reward, option)
        pending = self._pending
        if pending is None:
            return
        if option == RobotOption.INFORMATION_COLLECTION.value:
            row, col, count = map(int, state[:3])
            name = _get_action_name(option, int(action))
            if (pending["row"] == row and pending["col"] == col and
                    pending["collected_before"] == count and
                    pending["recommendation"] == name):
                pending["executed"] = True
                pending["success"] = int(next_state[2]) > count
        self._pending = None
