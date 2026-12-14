"""
STEP 3 -- C1 coupled hierarchical client.

Coupling definition (as agreed): language enters the CLIENT'S STATE and its
meaning must be LEARNED through optimisation. Concretely:

- Every Q-table (manager + all three workers) gains a context dimension:
    state = (row, col, info_collected, has_saved, ctx),  ctx in {0..K}
  ctx = 0 before the report; after the trigger, an INTERNAL parser maps the
  raw report string to a context id (1..K).
- The parser is simulated at the same accuracy as LUCIFER's grounding cache
  (symmetric comparison), memoised per unique report string.
- NO mask, NO prior bias, NO exploit switch, NO reward shaping: hazard
  avoidance must be learned per context slice from the collision penalty.
- ctx is self-resetting per episode: while visited_information_state is
  False (i.e. after env.reset), ctx returns to 0.

Fairness: same environment, pool, collision penalty, epsilon schedule, and
episode budget as the decoupled variants.
"""

import numpy as np
from hierarchical_agents import LearningAgentHierarchical


class SimulatedInternalParser:
    """C1's in-agent language component: report string -> context id.
    Shared by manager and workers so they always agree on ctx."""

    def __init__(self, pool, accuracy=0.995, seed=None):
        self.ids = [c.config_id for c in pool]
        self.report_to_id = {r: c.config_id for c in pool for r in c.reports}
        self.accuracy = accuracy
        self.rng = np.random.default_rng(seed)
        self.cache = {}
        self.parse_calls = 0
        self.cache_hits = 0

    def parse(self, report_text):
        """Returns (ctx_index in 1..K, correct: bool)."""
        true_id = self.report_to_id[report_text]
        if report_text in self.cache:
            self.cache_hits += 1
        else:
            self.parse_calls += 1
            if self.rng.random() < self.accuracy:
                self.cache[report_text] = true_id
            else:
                wrong = [i for i in self.ids if i != true_id]
                self.cache[report_text] = str(self.rng.choice(wrong))
        pid = self.cache[report_text]
        return self.ids.index(pid) + 1, pid == true_id


class C1LearningAgentHierarchical(LearningAgentHierarchical):
    """Coupled variant: identical HierQ machinery, language-in-state."""

    def __init__(self, env, action_space_size, ALPHA, GAMMA, EPSILON_MAX,
                 DECAY_RATE, EPSILON_MIN, parser: SimulatedInternalParser,
                 log_rewards_dir=None, learned_policy_dir=None):
        # Coupled client uses NO decoupled signal machinery by definition.
        super().__init__(env, action_space_size, ALPHA, GAMMA, EPSILON_MAX,
                         DECAY_RATE, EPSILON_MIN, log_rewards_dir,
                         learned_policy_dir, use_llm=False,
                         use_attention=False, use_action_toggle=False)
        self.parser = parser
        self.n_ctx = len(parser.ids) + 1          # 0 = no report yet
        # Re-shape the Q-table with the context dimension appended to state.
        self.Q_table = np.zeros((*self.num_states, self.n_ctx, self.action_space_size))
        self.ctx = 0
        self.last_parse_correct = None

    def _get_state(self, obs):
        """State augmentation with self-resetting per-episode context."""
        if not self.env.sar_robot.visited_information_state:
            self.ctx = 0                           # pre-trigger / new episode
            self.last_parse_correct = None
        elif self.ctx == 0:
            # Trigger just happened: parse THIS episode's raw report once.
            self.ctx, self.last_parse_correct = self.parser.parse(
                self.env.sar_robot.active_report)
        return (*(int(x) for x in obs), self.ctx)
