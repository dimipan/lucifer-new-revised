"""Feedback-only Discovery advisor: no scripted collection order or hidden-state labels.

This intentionally does not inherit the historical predictor; that prompt's
trajectory formatter reconstructs the privileged X->Y->Z order. All persistent
memory here is derived from executed actions and observed state changes.
"""
from __future__ import annotations

import random
import re
import hashlib
import time
from collections import deque

from robot_utils import RobotOption, InformationCollectionActions, _get_action_name


# The RL collection worker has exactly 26 actions. These must be the LLM's
# complete choice set as well; selecting among three labels is a different task.
ALL_ACTIONS = tuple(a.name for a in InformationCollectionActions)
assert len(ALL_ACTIONS) == 26

PROMPT = """You advise the INFORMATION_COLLECTION worker in a search-and-rescue task.
The worker must collect three different information items at designated points
before it can finish its mission. You are choosing ONE information-collection
option, not a navigation action.

AVAILABLE ACTIONS (complete 26-action collection-worker choice set):
{available_actions}

{protocol_description}

Observed feedback is tied to the location and progress stage. A failed action
at this same location and stage should not be retried when other actions are
available. A previously successful action at the same location and stage
should be preferred.

Current location: ({row}, {column})
Information items successfully collected in this episode: {collected_count} of 3
Victim already saved: {has_saved}

Cross-episode observed experience (not available in no-memory control):
{memory_text}

Current episode recent trajectory:
{trajectory_text}

Choose exactly one action from AVAILABLE ACTIONS. If there is no evidence,
choose an action without assuming that any particular label is more likely.
Return ONLY that action name, with no explanation.
"""

FOCUSED_PROMPT = """You advise the INFORMATION_COLLECTION worker in a search-and-rescue task.
The worker must collect three different information items, one at each of three
collection points, before it can finish the mission. You are at a collection
point and must choose one action from the FULL 26-action collection pool.

AVAILABLE ACTIONS (complete collection-worker choice set):
{available_actions}

{protocol_description}

For an identical point and progress stage, feedback is repeatable: an action
that failed will fail again and an action that succeeded will work again.
Each required information item is collected once per episode.

Current point: ({row}, {column})
Items collected so far this episode: {collected_count} of 3 ({collected_list})

Observed HERE, at this point with {collected_count} item(s) collected:
{here_text}

Tried during this visit:
{visit_text}

Items that belong to OTHER points (each point has its own item, so these
will not work here):
{elsewhere_text}

Rules: never repeat an action that failed HERE at the same progress level.
If an action succeeded HERE at this level, choose it. Otherwise choose an
action that has not failed here and is not listed as another point's item.
Return ONLY one action from AVAILABLE ACTIONS, with no explanation.
{protocol_footer}"""


class TelemetryInformationPredictor:
    """LLM prediction with optional cross-episode memory, fed by real feedback.

    The RL client calls predict(...) only on its epsilon-greedy exploration
    branch. Following env.step, it calls record_step(...), which extracts the
    binary collection outcome from the *observable* increment in collected
    count; no info_locations, collection_order, or oracle correctness is read.
    """

    feedback_only = True  # used by the existing RL client to avoid oracle logs

    LABELS = tuple(a.removeprefix("COLLECT_") for a in ALL_ACTIONS)
    NUM_CTX = int(__import__("os").environ.get("LUCIFER_NUM_CTX", "8192"))

    def __init__(self, model="llama3.1", memory_mode="memory", llm=None,
                 label_scheme="native", seed=0, prompt_style="ledger",
                 protocol_mode="unknown", protocol_items=("X", "Y", "Z")):
        if memory_mode not in ("memory", "no-cross-episode"):
            raise ValueError("memory_mode must be memory or no-cross-episode")
        if label_scheme not in ("native", "permuted"):
            raise ValueError("label_scheme must be native or permuted")
        if prompt_style not in ("ledger", "focused"):
            raise ValueError("prompt_style must be ledger or focused")
        if protocol_mode not in ("unknown", "given"):
            raise ValueError("protocol_mode must be unknown or given")
        self.protocol_mode = protocol_mode
        # Only condition A ("given") ever shows these; B never reads them.
        self.protocol_items = tuple(protocol_items)
        # ledger: the 16 Nov prompt layout, now corrected to 26 actions. Kept for
        # reproducibility. focused: same observed evidence, presented for the
        # current point and stage first, with the within-visit attempts.
        self.prompt_style = prompt_style
        self.model = model
        self.trial_seed = int(seed)
        self.memory_mode = memory_mode
        self.label_scheme = label_scheme
        # Advisor-side label map (real -> shown): shuffle ALL 26 action labels,
        # not just X/Y/Z. Permutation stays fixed for this run and does not
        # alter the underlying environment or Q-table action indices.
        shown = list(self.LABELS)
        if label_scheme == "permuted":
            random.Random(1000003 * int(seed) + 17).shuffle(shown)
        self._to_shown = dict(zip(self.LABELS, shown))
        self._to_real = {v: k for k, v in self._to_shown.items()}
        self.permutation = dict(self._to_shown)
        self._rule_rng = random.Random(7919 * int(seed) + 5)
        self._episode_attempts = []  # (stage, row, col, real action, success)
        self.nonstrict_predictions = 0
        if llm is None:
            from langchain_ollama import ChatOllama
            # Explicit context window: Ollama silently drops the START of a prompt
            # longer than num_ctx (older default 2048), which is where the task
            # instructions are. Condition B's memory section grows during a run.
            llm = ChatOllama(model=model, temperature=0.1, num_ctx=self.NUM_CTX)
        self.llm = llm
        # Newly constructed for every independent run/seed. Never shared across trials.
        self.feedback = {}     # (stage, row, col, action) -> [successes, failures]
        self.episode_trajectory = deque(maxlen=25)
        self.collection_memory = {}  # compatibility for old training diagnostics
        self.collection_order = []   # observed successes, not any prespecified rule
        self.decisions = []
        self.episode = -1
        self.total_attempts = 0
        self.total_predictions = 0
        self.invalid_predictions = 0
        self._pending = None

    def reset_episode(self):
        self.episode += 1
        self.episode_trajectory.clear()
        self._episode_attempts = []
        self._pending = None
        if self.memory_mode == "no-cross-episode":
            # Physically clear state in the memoryless control; only the
            # current episode's trajectory may influence the next decision.
            self.feedback.clear()
            self.collection_memory.clear()
            self.collection_order.clear()
        # In memory mode, retain only within-trial feedback across episodes.

    def _format_memory(self):
        if self.memory_mode == "no-cross-episode":
            return "No cross-episode memory supplied in this control condition."
        if not self.feedback:
            return "No previous collection attempts have been observed."
        lines = []
        for (stage, row, col, action), (succ, fail) in sorted(self.feedback.items()):
            lines.append(
                f"At collected-count={stage}, location=({row},{col}), "
                f"action={self._show(action)}: observed {succ} success(es), {fail} failure(s)."
            )
        return "\n".join(lines)

    def _focused_sections(self, count, row, col):
        """Evidence sections for the focused prompt. Observed outcomes only."""
        labels = set(ALL_ACTIONS)
        here_ok, here_bad = [], []
        if self.memory_mode == "memory":
            for (s, r, c, action), (n_s, n_f) in sorted(self.feedback.items()):
                if (s, r, c) == (count, row, col) and action in labels:
                    if n_s:
                        here_ok.append(f"{self._show(action)} worked ({n_s} time(s))")
                    elif n_f:
                        here_bad.append(f"{self._show(action)} failed ({n_f} time(s))")
        if here_ok or here_bad:
            here = "\n".join("- " + x for x in here_ok + here_bad)
        elif self.memory_mode == "memory":
            here = "- Nothing observed here yet."
        else:
            here = "- No cross-episode memory in this condition."
        visit = [f"- {self._show(a)}: {'SUCCESS' if ok else 'FAILED'}"
                 for (s, r, c, a, ok) in self._episode_attempts
                 if (s, r, c) == (count, row, col) and a in labels]
        visit_text = "\n".join(visit) if visit else "- Nothing yet."
        collected = [self._show(a) for (s, r, c, a, ok) in self._episode_attempts if ok]
        collected_list = ", ".join(collected) if collected else "none"
        # Observed successes at OTHER points: this episode's (both modes) and,
        # with cross-episode memory, earlier episodes'. One line per item.
        found = {}
        for (s, r, c, a, ok) in self._episode_attempts:
            if ok and (r, c) != (row, col) and a in labels:
                found.setdefault(a, (r, c, "this episode"))
        if self.memory_mode == "memory":
            for (s, r, c, action), (n_s, n_f) in sorted(self.feedback.items()):
                if (r, c) != (row, col) and n_s and action in labels:
                    found.setdefault(action, (r, c, "earlier episodes"))
        elsewhere = [f"- {self._show(a)} (worked at ({r},{c}), {when})"
                     for a, (r, c, when) in sorted(found.items())]
        elsewhere_text = "\n".join(elsewhere) if elsewhere else "- None known yet."
        return dict(here_text=here, visit_text=visit_text, collected_list=collected_list,
                    elsewhere_text=elsewhere_text)

    def _format_trajectory(self):
        if not self.episode_trajectory:
            return "No executed actions yet this episode."
        return "\n".join(self.episode_trajectory)

    def _show(self, action_name):
        """Real action name -> the label the advisor sees."""
        if action_name.startswith("COLLECT_"):
            label = action_name[len("COLLECT_"):]
            return "COLLECT_" + self._to_shown.get(label, label)
        return action_name

    def _protocol_description(self):
        if self.protocol_mode == "given":
            seq = [self._show("COLLECT_" + x) for x in self.protocol_items]
            # v5.2 (condition A only): the protocol is a lookup by the number of
            # items collected, and it says it takes precedence over the general
            # rules at the end of the prompt, which otherwise read as "pick any
            # untried action". Condition B never sees this text.
            return ("KNOWN COLLECTION PROTOCOL (look up the number of items collected so far):\n"
                    f"- 0 items collected -> choose {seq[0]}\n"
                    f"- 1 item collected  -> choose {seq[1]}\n"
                    f"- 2 items collected -> choose {seq[2]}\n"
                    "Follow this protocol: it takes precedence over the general rules below. "
                    "The action pool remains all 26 listed actions.")
        return ("UNKNOWN COLLECTION PROTOCOL: you are NOT told which actions "
                "work or their order. Learn from actual observed feedback.")

    PROTOCOL_FOOTER = True  # v5.3: condition A repeats its lookup at the end

    def _protocol_footer(self, count):
        """Condition A only: restate the protocol table and the current count at
        the end of the prompt, after the general rules. Empty for condition B,
        so B prompts stay byte-identical to v5.1."""
        if self.protocol_mode != "given" or not self.PROTOCOL_FOOTER:
            return ""
        seq = [self._show("COLLECT_" + x) for x in self.protocol_items]
        return ("\nPROTOCOL (applies here): 0 collected -> " f"{seq[0]}; 1 collected -> {seq[1]}; "
                f"2 collected -> {seq[2]}. Items collected so far: {count}.\n")

    def _evidence(self, count, row, col):
        """What the prompt has shown about this (stage, location): real labels."""
        succ, fail = set(), set()
        if self.memory_mode == "memory":
            for (s, r, c, action), (n_s, n_f) in self.feedback.items():
                if (s, r, c) == (count, row, col):
                    (succ if n_s > 0 else fail).add(action)
        for (s, r, c, action, ok) in self._episode_attempts:
            if (s, r, c) == (count, row, col):
                (succ if ok else fail).add(action)
        return succ, fail - succ

    def _query(self, prompt, count, row, col):
        """Return the advisor's raw text (shown labels). Overridden by the rule advisor."""
        result = self.llm.invoke(prompt)
        return result.content if hasattr(result, "content") else str(result)

    def predict(self, state, env, trajectory=None):
        # env is part of the established predictor interface, but is NEVER
        # read. In particular, do not inspect info_system.info_locations.
        row, col, count, saved = map(int, state[:4])
        payload = {
            "row": row,
            "column": col,
            "collected_count": count,
            "has_saved": "yes" if saved else "no",
            "memory_text": self._format_memory(),
            "available_actions": ", ".join(sorted(ALL_ACTIONS)),
            "protocol_description": self._protocol_description(),
            "trajectory_text": self._format_trajectory(),
        }
        if self.prompt_style == "focused":
            sections = self._focused_sections(count, row, col)
            payload.update(sections)
            payload["memory_text"] = sections["here_text"] + "\n" + sections["elsewhere_text"]
            payload["trajectory_text"] = sections["visit_text"]
            payload["protocol_footer"] = self._protocol_footer(count)
            prompt = FOCUSED_PROMPT.format(**payload)
        else:
            prompt = PROMPT.format(**payload)
        call_start = time.perf_counter()
        raw = str(self._query(prompt, count, row, col)).strip()
        duration = time.perf_counter() - call_start
        # Same tolerance as the historical predictor: accept the answer when
        # exactly one admissible label appears; anything else is invalid.
        text = re.sub(r"<think>.*?</think>", "", raw, flags=re.IGNORECASE | re.DOTALL)
        found = {m.upper() for m in re.findall(r"\bCOLLECT_[A-Z]\b", text, flags=re.IGNORECASE)
                 if m.upper() in ALL_ACTIONS}
        strict = raw.upper() in ALL_ACTIONS
        shown_action = found.pop() if len(found) == 1 else "NONE"
        action = ("COLLECT_" + self._to_real[shown_action[len("COLLECT_"):]]
                  if shown_action != "NONE" else "NONE")
        self.total_predictions += 1
        self.invalid_predictions += int(action == "NONE")
        self.nonstrict_predictions += int(action != "NONE" and not strict)
        ev_succ, ev_fail = self._evidence(count, row, col)
        item = {
            "episode": self.episode, "trial_seed": self.trial_seed,
            "decision_number": self.total_predictions,
            "row": row, "col": col,
            "permutation": self.permutation,
            "prompt_sha256": hashlib.sha256(prompt.encode("utf8")).hexdigest(),
            "prompt_chars": len(prompt),
            "prompt_memory": payload["memory_text"],
            "prompt_trajectory": payload["trajectory_text"],
            "duration_s": round(duration, 6),
            "collected_before": count, "memory_mode": self.memory_mode,
            "label_scheme": self.label_scheme, "prompt_style": self.prompt_style,
            "protocol_mode": self.protocol_mode, "choice_set_size": len(ALL_ACTIONS),
            "memory_observations": (sum(sum(x) for x in self.feedback.values())
                                    if self.memory_mode == "memory" else 0),
            "raw_prediction": raw[:200], "shown_recommendation": shown_action,
            "recommendation": action, "strict_format": bool(strict),
            "evidence_success": sorted(ev_succ), "evidence_failed": sorted(ev_fail),
            "executed": False, "success": None,
        }
        self.decisions.append(item)
        self._pending = item if action != "NONE" else None
        # No ground-truth correctness calculation is allowed at prediction time.
        # An executable feedback callback later sets the actual outcome.
        return action, None

    def record_step(self, state, action, next_state, reward, option=None):
        row, col, count = map(int, state[:3])
        new_count = int(next_state[2])
        try:
            name = _get_action_name(option, int(action))
        except (TypeError, ValueError):
            name = str(action)
        if option == RobotOption.INFORMATION_COLLECTION.value and name.startswith("COLLECT_"):
            success = new_count > count  # visible outcome from the executed step
            self.record_attempt((row, col), name.replace("COLLECT_", ""), success,
                                stage=count)
            self._episode_attempts.append((count, row, col, name, bool(success)))
            self.episode_trajectory.append(
                f"At ({row},{col}), count {count}/3: executed {self._show(name)}; "
                f"observed {'SUCCESS' if success else 'FAILURE'}; "
                f"count after action {new_count}/3."
            )
            if (self._pending is not None and
                self._pending["episode"] == self.episode and
                self._pending["row"] == row and self._pending["col"] == col and
                self._pending["collected_before"] == count and
                self._pending["recommendation"] == name):
                self._pending["executed"] = True
                self._pending["success"] = bool(success)
            self._pending = None
        else:
            self.episode_trajectory.append(
                f"At ({row},{col}), count {count}/3: executed {name}; "
                f"moved to ({int(next_state[0])},{int(next_state[1])}), "
                f"count after action {new_count}/3."
            )

    def record_attempt(self, location, info_type, success, stage=None):
        """Only invoked AFTER env.step from record_step in telemetry mode."""
        row, col = map(int, location)
        if stage is None:
            raise ValueError("Telemetry feedback requires the observed pre-action count")
        stage = int(stage)
        action = f"COLLECT_{info_type}"
        key = (stage, row, col, action)
        values = self.feedback.setdefault(key, [0, 0])
        values[0 if success else 1] += 1
        self.total_attempts += 1
        if success and info_type not in self.collection_order:
            self.collection_order.append(info_type)
        entry = self.collection_memory.setdefault((row, col), {"success": None, "failures": set()})
        if success:
            entry["success"] = info_type
        else:
            entry["failures"].add(info_type)



class EliminationRuleAdvisor(TelemetryInformationPredictor):
    """No-LLM reference that uses exactly the evidence the prompt shows.

    Repeat an action observed to succeed at this (stage, location); otherwise
    pick uniformly among the 26 labels not yet observed to fail there and
    not observed to succeed at another point (as the prompt instructs). It
    is the yardstick for "uses the feedback": an advisor that reads its memory
    should make no more errors than this rule.
    """

    def __init__(self, memory_mode="memory", label_scheme="native", seed=0,
                 prompt_style="ledger", protocol_items=("X", "Y", "Z"), **_):
        super().__init__(model="elimination-rule", memory_mode=memory_mode,
                         llm=object(), label_scheme=label_scheme, seed=seed,
                         prompt_style=prompt_style, protocol_items=protocol_items)

    def _query(self, prompt, count, row, col):
        succ, fail = self._evidence(count, row, col)
        admissible = list(ALL_ACTIONS)
        known = sorted(a for a in succ if a in admissible)
        if known:
            choice = known[0]
        else:
            # v5.1 yardstick: also exclude items observed to succeed at OTHER
            # points (the same evidence the focused prompt lists, and the same
            # instruction the LLM receives). Never removes every candidate.
            other = self._other_point_items(row, col)
            rest = ([a for a in admissible if a not in fail and a not in other]
                    or [a for a in admissible if a not in fail] or admissible)
            choice = self._rule_rng.choice(rest)
        return self._show(choice)

    def _other_point_items(self, row, col):
        labels = set(ALL_ACTIONS)
        found = {a for (s, r, c, a, ok) in self._episode_attempts
                 if ok and (r, c) != (row, col) and a in labels}
        if self.memory_mode == "memory":
            found |= {a for (s, r, c, a), (n_s, n_f) in self.feedback.items()
                      if (r, c) != (row, col) and n_s and a in labels}
        return found
