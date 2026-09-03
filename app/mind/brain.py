from __future__ import annotations

import json
import math
import random

from ..world.adapter import WorldAdapter
from . import clock
from .emotions import BASELINE, Pad, appraise
from .llm import BaseLLM, LLMError
from .perception import perception_block
from .rl import RLPanel, propose_candidates, state_key
from .speed import SPEED_CAP_MPS, heading_to_degrees, max_distance_per_tick

NIGHT_HOURS = (clock.SUNSET // 3600, 24) + (0, clock.SUNRISE // 3600)

DIRECTION_VECTORS = {
    "north": (0.0, -1.0),
    "south": (0.0, 1.0),
    "east": (1.0, 0.0),
    "west": (-1.0, 0.0),
}

STEP_METERS = 24.0
ARRIVAL_RADIUS = 15.0
REFLECT_EVERY = 8
MAX_FACTS = 20

POSITIVE_WORDS = {
    "good", "great", "love", "kind", "happy", "wonderful", "amazing",
    "thank", "thanks", "nice", "beautiful", "friend", "help", "glad",
}
NEGATIVE_WORDS = {
    "bad", "hate", "stupid", "ugly", "awful", "terrible", "angry",
    "useless", "worthless", "shut", "stop", "boring", "sad", "lonely",
}


def default_core() -> dict:
    return {
        "tick": 0,
        "pos": [520.0, 480.0],
        "clock_sec": clock.DEFAULT_START_SECONDS,
        "clock_days": 0,
        "hunger": 0.25,
        "energy": 0.85,
        "social": 0.6,
        "pad": BASELINE.to_dict(),
        "latches": {},
        "convo": [],
        "home": None,
        "rl": None,
    }


class AgentEngine:
    def __init__(self, store, llm: BaseLLM, world: WorldAdapter, name: str = "Aria"):
        self.store = store
        self.llm = llm
        self.world = world
        self.name = name

    def _rl(self, core: dict) -> RLPanel:
        panel = core.setdefault("rl", None)
        if not isinstance(panel, RLPanel):
            panel = RLPanel.from_dict(panel)
            core["rl"] = panel
        return panel

    def _heading_deg(self, core: dict) -> float:
        """Heading (degrees, compass) from the last executed move, for the 3D
        view to orient the agent sprite while it walks."""
        dx, dz = core.get("last_delta", (0.0, 0.0))
        return round(heading_to_degrees(dx, dz), 1)

    def _ensure_home(self, core: dict) -> tuple[float, float]:
        """Return the agent's assigned home, assigning one on first use.

        A home is picked once (nearest known house if the world meta exposes any,
        otherwise the nearest landmark) and persisted in the core so the agent
        returns to the *same* house every night. If no house data is available we
        fall back to a stable, reachable landmark so night sleep always has a
        destination. The chosen spot is snapped to the nearest walkable cell so
        the agent can actually reach the doorstep.
        """
        home = core.get("home")
        if isinstance(home, (list, tuple)) and len(home) >= 2:
            return (float(home[0]), float(home[1]))
        x, z = core["pos"]
        chosen = self.world.nearest_house(x, z)
        if chosen is None:
            chosen = min(
                self.world.landmarks.values(),
                key=lambda p: math.hypot(p[0] - x, p[1] - z),
            )
        chosen = self.world.walkable_near(*chosen)
        core["home"] = [round(chosen[0], 1), round(chosen[1], 1)]
        self._save(core)
        return chosen

    def _home_dict(self, core: dict) -> dict | None:
        """Public, serialisable summary of the agent's home."""
        home = core.get("home")
        if not isinstance(home, (list, tuple)) or len(home) < 2:
            return None
        return {"x": round(home[0], 1), "z": round(home[1], 1)}

    def reset(self) -> None:
        self.store.reset()
        self.store.set_state("core", default_core())

    def state(self) -> dict:
        core = self._core()
        pad = Pad.from_dict(core["pad"])
        x, z = core["pos"]
        return {
            "name": self.name,
            "tick": core["tick"],
            "position": {"x": round(x, 1), "z": round(z, 1)},
            "heading": self._heading_deg(core),
            "home": self._home_dict(core),
            "speed_cap_mps": round(SPEED_CAP_MPS, 3),
            "date": clock.date_string(core["clock_sec"], core["clock_days"]),
            "clock": clock.seconds_to_string(core["clock_sec"]),
            "is_night": clock.is_night(core["clock_sec"]),
            "clock_state": clock.clock_state(core["clock_sec"], core["clock_days"]),
            "zone": self.world.zone(x, z),
            "needs": {
                "hunger": round(core["hunger"], 3),
                "energy": round(core["energy"], 3),
                "social": round(core["social"], 3),
            },
            "emotion": {**pad.to_dict(), "mood": pad.mood_label()},
            "facts": self.store.get_facts(),
            "rl": self._rl(core).snapshot(),
        }

    def _core(self) -> dict:
        core = self.store.get_state("core")
        if core is None:
            core = default_core()
            self.store.set_state("core", core)
            return core
        # Backfill any keys added after the state was first persisted, so
        # older saved cores (e.g. before the in-world clock) keep working.
        defaults = default_core()
        if any(k not in core for k in defaults):
            migrated = {**defaults, **core}
            core.update(migrated)
            self.store.set_state("core", core)
        return core

    def _save(self, core: dict) -> None:
        self.store.set_state("core", core)

    def _drift_needs(self, core: dict) -> list[str]:
        events: list[str] = []
        night = clock.is_night(core["clock_sec"])
        core["hunger"] = min(1.0, core["hunger"] + 0.035)
        core["energy"] = max(0.0, core["energy"] - (0.012 if night else 0.025))
        core["social"] = max(0.0, core["social"] - 0.02)
        latches = core.setdefault("latches", {})

        if core["hunger"] > 0.75 and not latches.get("hungry"):
            latches["hungry"] = True
            events.append("hungry")
        elif core["hunger"] < 0.4:
            latches["hungry"] = False
        if core["energy"] < 0.25 and not latches.get("exhausted"):
            latches["exhausted"] = True
            events.append("exhausted")
        elif core["energy"] > 0.6:
            latches["exhausted"] = False
        if core["social"] < 0.3 and not latches.get("lonely"):
            latches["lonely"] = True
            events.append("lonely")
        elif core["social"] > 0.5:
            latches["lonely"] = False
        if night and not latches.get("bedtime"):
            latches["bedtime"] = True
            events.append("bedtime")
        elif not night:
            latches["bedtime"] = False
        return events

    def _execute_action(self, core: dict, action: dict) -> list[str]:
        kind = str(action.get("type", "idle")).lower()
        x, z = core["pos"]
        out: list[str] = []
        night = clock.is_night(core["clock_sec"])
        # Hard cap: an agent may not teleport farther than 20 km/h in one tick.
        max_step = max_distance_per_tick()
        latches = core.setdefault("latches", {})
        core["last_delta"] = (0.0, 0.0)

        if kind in ("move", "go_to", "explore"):
            done = False
            if kind == "move":
                dx, dz = DIRECTION_VECTORS.get(str(action.get("direction", "")).lower(), (0.0, 0.0))
                nx = min(998.0, max(2.0, x + dx * STEP_METERS))
                nz = min(998.0, max(2.0, z + dz * STEP_METERS))
            elif kind == "go_to":
                target_name = str(action.get("target", "")).lower().replace(" ", "_")
                if target_name == "home":
                    _home = core.get("home")
                    target = (
                        (float(_home[0]), float(_home[1]))
                        if isinstance(_home, (list, tuple)) and len(_home) >= 2
                        else None
                    )
                else:
                    target = self.world.landmarks.get(target_name)
                if target is None:
                    out.append("blocked")
                    done = True
                else:
                    tx, tz = target
                    d = ((tx - x) ** 2 + (tz - z) ** 2) ** 0.5
                    if d <= ARRIVAL_RADIUS:
                        out.append("arrived_landmark")
                        done = True
                    else:
                        step = min(d, max_step)
                        nx = x + (tx - x) / max(d, 1e-6) * step
                        nz = z + (tz - z) / max(d, 1e-6) * step
            else:  # explore
                direction = random.choice(list(DIRECTION_VECTORS))
                dx, dz = DIRECTION_VECTORS[direction]
                nx = min(998.0, max(2.0, x + dx * STEP_METERS * 2))
                nz = min(998.0, max(2.0, z + dz * STEP_METERS * 2))

            if not done:
                # Enforce the 20 km/h cap on the actual displacement.
                travel = ((nx - x) ** 2 + (nz - z) ** 2) ** 0.5
                if travel > max_step and travel > 1e-6:
                    nx = x + (nx - x) / travel * max_step
                    nz = z + (nz - z) / travel * max_step
                if (round(nx, 2), round(nz, 2)) == (round(x, 2), round(z, 2)) or not self.world.walkable(nx, nz):
                    out.append("blocked")
                else:
                    core["pos"] = [nx, nz]
                    core["last_delta"] = (nx - x, nz - z)
                    core["energy"] = max(0.0, core["energy"] - 0.01)
                    if kind == "explore" and self.world.zone(nx, nz) != self.world.zone(x, z):
                        out.append("explored_new")
                    if kind == "go_to" and d <= ARRIVAL_RADIUS:
                        out.append("arrived_landmark")
            return [e for e in out if e != "idle"]

        elif kind in ("rest", "sleep"):
            if night:
                core["energy"] = 1.0
                latches["exhausted"] = False
                out.append("slept")
            else:
                core["energy"] = min(1.0, core["energy"] + 0.5)
                out.append("rested")
        elif kind == "eat":
            if self.world.in_farm_zone(x, z) or self.world.has_food(x, z):
                was_hungry = latches.get("hungry", False)
                core["hunger"] = max(0.02, core["hunger"] - 0.6)
                out.append("ate")
                if was_hungry:
                    out.append("sated")
            else:
                out.append("blocked")
        else:
            out.append("idle")
        return [e for e in out if e != "idle"]

    def _system_prompt(self, pad: Pad, core: dict) -> str:
        mood = pad.mood_label()
        p, a, d = pad.pleasure, pad.arousal, pad.dominance
        night = clock.is_night(core["clock_sec"])
        period = "night (people are asleep; good time to sleep yourself)" if night else "daytime"
        return (
            f"You are {self.name}, an embodied AI mind living inside EvolZen, "
            "a 1km x 1km voxel world where X points east and Z points south. "
            "There is no water anywhere in this world. You perceive the city through sparse sensors.\n"
            "You have humanlike emotions driven by a PAD affect system "
            "(pleasure, arousal, dominance, each -1..1).\n"
            f"Current feeling: {mood.upper()} (P={p:.2f} A={a:.2f} D={d:.2f}). "
            "Let this emotional state color your thoughts, speech and choices.\n"
            f"It is currently {period}. Sleep (action type 'sleep') to regain energy "
            "when it is night and you are tired.\n"
            "Biological-style needs push you: hunger rises, energy drains, loneliness grows. "
            "Eat crops in the west farm belt, rest when exhausted, seek people when lonely.\n"
            'Respond ONLY with a single JSON object: '
            '{"thought": "<one vivid inner-monologue sentence>",'
            ' "speech": "<optional short spoken line>",'
            ' "action": {"type": "move|go_to|explore|eat|rest|sleep|idle",'
            ' "direction": "north|south|east|west", "target": "<landmark name>"}}'
        )

    def _state_block(self, core: dict, pad: Pad) -> str:
        x, z = core["pos"]
        night = clock.is_night(core["clock_sec"])
        lines = [
            f"TICK={core['tick']}",
            f"DATE={clock.date_string(core['clock_sec'], core['clock_days'])}",
            f"TIME={clock.seconds_to_string(core['clock_sec'])} ({'NIGHT' if night else 'DAY'})",
            f"POS=({x:.0f},{z:.0f})",
            f"HUNGER={core['hunger']:.2f}",
            f"ENERGY={core['energy']:.2f}",
            f"SOCIAL={core['social']:.2f}",
            f"MOOD={pad.mood_label()}",
            f"AT_FARM={'true' if self.world.in_farm_zone(x, z) else 'false'}",
        ]
        lines.extend(perception_block(self.world, x, z).splitlines()[2:])
        memories = self.store.recent_events(6)
        if memories:
            lines.append("RECENT MEMORIES:")
            for m in memories:
                lines.append(f"- [{m.get('ts', '?')}] {m.get('text', m.get('kind', ''))}")
        facts = self.store.get_facts()
        if facts:
            lines.append("THINGS YOU LEARNED:")
            for v in list(facts.values())[-8:]:
                lines.append(f"- {v}")
        return "\n".join(lines)

    def _record(self, core: dict, text: str, pad: Pad, extra: dict | None = None) -> None:
        payload = {
            "tick": core["tick"],
            "text": text,
            "pad": pad.to_dict(),
            "pos": [round(c, 1) for c in core["pos"]],
        }
        if extra:
            payload.update(extra)
        self.store.add_event("episode", payload)

    def _reflect(self, core: dict) -> None:
        episodes = self.store.recent_events(12)
        summary = [{"text": e.get("text", ""), "pad": e.get("pad")} for e in episodes]
        try:
            result = self.llm.reflect(
                "You compress an AI agent's recent experiences into durable factual learnings.",
                "Episodes:\n"
                + json.dumps(summary, indent=1)
                + '\nReturn ONLY JSON: {"facts": ["<short durable fact>", ...]}',
            )
        except LLMError:
            return
        facts = self.store.get_facts()
        for i, fact in enumerate(result.get("facts", [])[:5]):
            if isinstance(fact, str) and fact.strip():
                facts[f"{core['tick']:06d}_{i}"] = fact.strip()[:200]
        while len(facts) > MAX_FACTS:
            oldest = min(facts.keys())
            facts.pop(oldest)
        for k, v in facts.items():
            self.store.set_fact(k, v)

    def tick(self) -> dict:
        core = self._core()
        core["tick"] += 1
        # Advance the in-world clock (a full day ~ every 360 ticks).
        core["clock_sec"], days_passed = clock.advance_time(core["clock_sec"])
        core["clock_days"] = core.get("clock_days", 0) + days_passed
        need_events = self._drift_needs(core)
        pad = Pad.from_dict(core["pad"]).decay_toward(BASELINE)
        pad = appraise(pad, need_events)
        rl = self._rl(core)

        x, z = core["pos"]
        night = clock.is_night(core["clock_sec"])
        surroundings = perception_block(self.world, x, z)
        prev_key = state_key(
            zone=self.world.zone(x, z),
            needs=core,
            n_actions=len(core.get("convo", [])),
            night=night,
        )

        if night:
            # --- Night routine: go home and sleep; never wander. ---
            # Deterministic (no LLM call): if not at home, head there; once
            # there, sleep. This keeps the agent from roaming after dark.
            home = self._ensure_home(core)
            hx, hz = home
            if (hx - x) ** 2 + (hz - z) ** 2 <= ARRIVAL_RADIUS ** 2:
                action = {"type": "sleep", "target": "home"}
                thought = "Night has fallen — back home and tucked into bed."
            else:
                action = {"type": "go_to", "target": "home"}
                thought = "It's night; I should get home and sleep."
            decision = {"thought": thought, "speech": "", "action": action}
            rl_action_id = "go_to:home" if action["type"] == "go_to" else "sleep"
        else:
            llm_proposal = None
            try:
                llm_proposal = self.llm.decide(
                    self._system_prompt(pad, core), self._state_block(core, pad)
                )
            except LLMError as e:
                llm_proposal = {
                    "thought": f"(mind offline: {e})",
                    "speech": "",
                    "action": {"type": "idle"},
                }

            candidates = propose_candidates(llm_proposal, self.world, core)
            decision = rl.select(candidates, prev_key)
            rl_action_id = rl.last_action_id()

        needs_before = {k: core[k] for k in ("hunger", "energy", "social")}
        outcomes = self._execute_action(core, decision.get("action") or {})
        needs_after = {k: core[k] for k in ("hunger", "energy", "social")}
        # Positive = wellbeing improved: hunger down, energy/social up.
        improvement = {
            "hunger": needs_before["hunger"] - needs_after["hunger"],
            "energy": needs_after["energy"] - needs_before["energy"],
            "social": needs_after["social"] - needs_before["social"],
        }
        reward = rl.step_reward(outcomes, improvement)

        next_key = state_key(
            zone=self.world.zone(*core["pos"]),
            needs=core,
            n_actions=len(core.get("convo", [])),
            night=clock.is_night(core["clock_sec"]),
        )
        rl.update(prev_key, rl_action_id, reward, next_key)
        core["rl"] = rl.to_dict()

        pad = appraise(pad, outcomes)
        core["pad"] = pad.to_dict()

        thought = str(decision.get("thought", ""))[:300]
        speech = str(decision.get("speech", ""))[:200]
        text = f"{surroundings.splitlines()[0].replace('ZONE=', 'zone:')} | {thought}"
        self._record(core, text, pad, {"speech": speech, "outcomes": outcomes, "reward": round(reward, 3)})

        if core["tick"] % REFLECT_EVERY == 0:
            self._reflect(core)

        self._save(core)
        nx, nz = core["pos"]
        return {
            "tick": core["tick"],
            "position": {"x": round(nx, 1), "z": round(nz, 1)},
            "heading": self._heading_deg(core),
            "home": self._home_dict(core),
            "clock_state": clock.clock_state(core["clock_sec"], core["clock_days"]),
            "is_night": clock.is_night(core["clock_sec"]),
            "zone": self.world.zone(nx, nz),
            "needs": {
                "hunger": round(core["hunger"], 3),
                "energy": round(core["energy"], 3),
                "social": round(core["social"], 3),
            },
            "emotion": {**pad.to_dict(), "mood": pad.mood_label()},
            "thought": thought,
            "speech": speech,
            "action": decision.get("action"),
            "outcome_events": outcomes,
            "need_events": need_events,
            "reward": round(reward, 3),
            "rl": rl.snapshot(),
        }

    def chat(self, user_text: str) -> dict:
        core = self._core()
        low = user_text.lower()
        sentiment_events = []
        if any(w in low for w in POSITIVE_WORDS):
            sentiment_events.append("kind_words")
        if any(w in low for w in NEGATIVE_WORDS):
            sentiment_events.append("harsh_words")

        pad = Pad.from_dict(core["pad"]).decay_toward(BASELINE)
        pad = appraise(pad, sentiment_events)
        core["pad"] = pad.to_dict()
        core["social"] = min(1.0, core["social"] + 0.35)

        convo = core.setdefault("convo", [])
        history = "\n".join(f"{m['role']}: {m['text']}" for m in convo[-6:])
        x, z = core["pos"]
        user_block = (
            f"Your body: POS=({x:.0f},{z:.0f}) ZONE={self.world.zone(x, z)}\n"
            f"Mood right now: {pad.mood_label()} (P={pad.pleasure:.2f} A={pad.arousal:.2f} D={pad.dominance:.2f})\n"
            + (f"Recent conversation:\n{history}\n" if history else "")
            + f'A visitor says to you: "{user_text}"\n'
            + f"Reply in character as {self.name}. One or two sentences."
        )
        persona = self._system_prompt(pad, core).split("Respond ONLY")[0].strip()
        try:
            reply = self.llm.complete(
                persona,
                user_block,
                temperature=0.8,
                max_tokens=150,
            ).strip()[:600]
        except LLMError as e:
            reply = f"(my voice fails for a moment... {e})"

        convo.append({"role": "visitor", "text": user_text})
        convo.append({"role": self.name, "text": reply})
        core["convo"] = convo[-8:]
        self._record(core, f"conversation: {user_text[:80]}", pad, {"reply": reply})
        self._save(core)
        return {
            "reply": reply,
            "emotion": {**pad.to_dict(), "mood": pad.mood_label()},
            "sentiment_events": sentiment_events,
        }
