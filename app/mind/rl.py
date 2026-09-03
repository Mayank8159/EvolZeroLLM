from __future__ import annotations

import random
from dataclasses import dataclass, field

from . import clock

# Action kinds the RL policy may re-rank.
ACTION_KINDS = ["go_to", "eat", "rest", "sleep", "move", "explore", "idle"]

# Reward shaping: positive for healthy outcomes, negative for wasted/blocked moves.
REWARDS: dict[str, float] = {
    "ate": 1.5,
    "sated": 0.6,
    "found_food": 0.9,
    "harvested": 1.1,
    "rested": 0.8,
    "slept": 1.2,
    "arrived_landmark": 0.5,
    "explored_new": 0.4,
    "idle": -0.05,
    "blocked": -0.6,
    "move": -0.02,
}

# Walkable voxel material ids (EvolZen walkable substrate). See README note.
WALKABLE_IDS = {3, 4, 13, 0}


def discretize(value: float, bins: tuple[float, ...], label: str) -> str:
    prev = None
    for b in list(bins):
        if value < b:
            return f"{label}:{prev}" if prev is not None else f"{label}:low"
        prev = b
    return f"{label}:high"


def state_key(*, zone: str, needs: dict, n_actions: int, night: bool = False) -> str:
    hunger = discretize(needs["hunger"], (0.4, 0.7), "H")
    energy = discretize(needs["energy"], (0.35, 0.65), "E")
    social = discretize(needs["social"], (0.3, 0.55), "S")
    zone_short = zone.replace(" ", "_")[:12]
    period = "N" if night else "D"
    return f"{zone_short}|{period}|{hunger}|{energy}|{social}|a:{n_actions}"


def _action_id(decision: dict) -> str:
    kind = str(decision.get("action", {}).get("type", "idle")).lower()
    if kind == "go_to":
        target = str(decision.get("action", {}).get("target", "")).lower()
        return f"go_to:{target}"
    if kind == "move":
        direction = str(decision.get("action", {}).get("direction", "")).lower()
        return f"move:{direction}"
    return kind


@dataclass
class RLPanel:
    """Small tabular RL controller that adapts the LLM's decisions to the world.

    The LLM proposes candidate actions; this panel accumulates a Q-table over a
    coarse state abstraction and, with epsilon-greedy exploration, re-ranks the
    LLM's proposal so behaviour drifts toward actions that earn reward in the
    current world state. It never mutates the black-box LLM weights; it only
    shapes which proposed action actually gets executed.
    """

    alpha: float = 0.1
    gamma: float = 0.9
    epsilon_start: float = 0.4
    epsilon_min: float = 0.05
    epsilon_decay: float = 0.9995
    q: dict[str, dict[str, float]] = field(default_factory=dict)
    n_updates: int = 0
    total_reward: float = 0.0
    _epsilon: float = 0.4

    def __post_init__(self) -> None:
        self._epsilon = self.epsilon_start

    def epsilon(self) -> float:
        return self._epsilon

    def _q_values(self, key: str) -> dict[str, float]:
        return self.q.setdefault(key, {a: 0.0 for a in ACTION_KINDS})

    def best_known(self, key: str, exclude: set[str]) -> tuple[str, float]:
        values = self._q_values(key)
        eligible = {a: v for a, v in values.items() if a in exclude}
        if not eligible:
            return "explore", 0.0
        best = max(eligible.items(), key=lambda kv: kv[1])
        return best

    def select(self, decisions: list[dict], key: str) -> dict:
        """Pick which LLM proposal to execute given the current state key.

        Adds an 'explore' proposal so the policy can discover the effects of
        actions the LLM did not naturally suggest. Returns one proposal dict.
        """
        pool = list(decisions)
        pool.append(
            {
                "thought": "(RL exploring)",
                "speech": "",
                "action": {"type": "explore"},
            }
        )
        ids = [_action_id(d) for d in pool]
        values = self._q_values(key)

        if random.random() < self._epsilon:
            chosen_id = random.choice(ids)
        else:
            by_val = sorted(
                ((values.get(pid, 0.0), idx) for idx, pid in enumerate(ids)),
                reverse=True,
            )
            chosen_id = ids[by_val[0][1]]

        chosen = pool[ids.index(chosen_id)]
        self._last = (key, chosen_id, values.get(chosen_id, 0.0))
        self._last_action_id = chosen_id
        return chosen

    def last_action_id(self) -> str:
        return getattr(self, "_last_action_id", "explore")

    def step_reward(self, outcomes: list[str], needs_delta: dict) -> float:
        """Compute a scalar reward. `needs_delta` is a dict of wellbeing
        improvements (higher=better): hunger down, energy/social up.
        """
        reward = 0.0
        for o in outcomes:
            reward += REWARDS.get(o, 0.0)
        reward += needs_delta.get("hunger", 0.0) * 1.5
        reward += needs_delta.get("energy", 0.0) * 1.0
        reward += needs_delta.get("social", 0.0) * 1.0
        self.total_reward += reward
        return reward

    def update(self, prev_key: str, prev_action_id: str, reward: float, next_key: str) -> None:
        prev_q = self._q_values(prev_key)
        next_q = self._q_values(next_key)
        best_next = max(next_q.values()) if next_q else 0.0
        td = reward + self.gamma * best_next - prev_q.get(prev_action_id, 0.0)
        prev_q[prev_action_id] = prev_q.get(prev_action_id, 0.0) + self.alpha * td
        self.n_updates += 1
        self._epsilon = max(self.epsilon_min, self._epsilon * self.epsilon_decay)

    def snapshot(self) -> dict:
        return {
            "n_updates": self.n_updates,
            "total_reward": round(self.total_reward, 3),
            "epsilon": round(self._epsilon, 4),
            "q_table_size": len(self.q),
        }

    def to_dict(self) -> dict:
        return {
            "alpha": self.alpha,
            "gamma": self.gamma,
            "n_updates": self.n_updates,
            "total_reward": round(self.total_reward, 4),
            "epsilon": self._epsilon,
            "q": self.q,
        }

    @classmethod
    def from_dict(cls, data: dict | None) -> RLPanel:
        if not data:
            return cls()
        panel = cls(
            alpha=float(data.get("alpha", 0.1)),
            gamma=float(data.get("gamma", 0.9)),
        )
        panel.n_updates = int(data.get("n_updates", 0))
        panel.total_reward = float(data.get("total_reward", 0.0))
        panel._epsilon = float(data.get("epsilon", panel.epsilon_start))
        panel.q = data.get("q") or {}
        return panel


def propose_candidates(decision: dict, world, core) -> list[dict]:
    """Expand the LLM's single proposed action into a small candidate set so the
    RL panel has something to re-rank. Every candidate keeps the LLM's original
    voice (thought/speech) so the mind always has something to say.
    """
    thought = str(decision.get("thought", ""))
    speech = str(decision.get("speech", ""))
    base = {"thought": thought, "speech": speech, "action": decision.get("action") or {}}
    candidates = [base]
    night = clock.is_night(core.get("clock_sec", 0))
    kind = str(decision.get("action", {}).get("type", "idle")).lower()
    if kind == "go_to":
        candidates.extend(
            [{"action": {"type": "rest"}}, {"action": {"type": "explore"}}]
        )
    elif kind == "eat":
        candidates.extend(
            [{"action": {"type": "explore"}}, {"action": {"type": "go_to", "target": "market"}}]
        )
    elif kind == "move" or kind == "rest":
        candidates.extend(
            [{"action": {"type": "explore"}}, {"action": {"type": "idle"}}]
        )
    else:
        candidates.extend([{"action": {"type": "explore"}}])
    if night and all(a.get("action", {}).get("type") != "sleep" for a in candidates):
        # At night the agent is nudged towards sleeping so its energy recovers.
        candidates.append({"action": {"type": "sleep"}})
    for c in candidates[1:]:
        c["thought"] = thought
        c["speech"] = speech
    return candidates
