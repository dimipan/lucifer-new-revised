"""
Simulated Discovery service (action-prediction output of the Signal Contract).

Drop-in replacement for LLM_InformationPredictor.InformationPredictor with the
same interface used by the client's exploration branch:
    predict(state, env) -> (action_name | 'NONE', is_correct)
    record_attempt(location, info_type, success)
    reset_episode()

At a valid info location with a pending collection, it returns the correct
'COLLECT_{type}' action with probability `accuracy`, otherwise a wrong type.
Elsewhere it returns 'NONE' (client falls through to random exploration),
mirroring the real predictor's behaviour. Calls are counted for the runtime
audit; unlike Grounding, Discovery predictions are state-dependent and
therefore NOT memoisable -- the per-call cost is irreducible by design.
"""

import numpy as np


class SimulatedInformationPredictor:
    def __init__(self, accuracy=0.95, seed=None):
        self.accuracy = accuracy
        self.rng = np.random.default_rng(seed)
        self.calls = 0
        self.correct = 0
        self.attempt_log = []

    # ------------------------------------------------------------ interface
    def predict(self, state, env, trajectory=None):
        info_system = env.sar_robot.info_system
        current_pos = [int(state[0]), int(state[1])]
        collected = int(state[2])
        target_type = None
        for loc in info_system.info_locations:
            if (current_pos == list(loc.position)
                    and collected == loc.collection_order):
                target_type = loc.info_type
                break
        if target_type is None:
            return 'NONE', False
        self.calls += 1
        types = [l.info_type for l in info_system.info_locations]
        if self.rng.random() < self.accuracy:
            self.correct += 1
            return f'COLLECT_{target_type}', True
        wrong = [t for t in types if t != target_type] or [target_type]
        return f'COLLECT_{self.rng.choice(wrong)}', False

    def record_attempt(self, location, info_type, success):
        self.attempt_log.append((tuple(location), info_type, bool(success)))

    def reset_episode(self):
        pass

    # Trajectory hooks used by the client (real predictor builds its trace
    # summaries from these; the simulated one only needs to accept them).
    def record_step(self, state, action, next_state, reward, option):
        pass

    @property
    def collection_memory(self):
        return {}

    collection_order = "simulated (fixed by info_system priorities)"
