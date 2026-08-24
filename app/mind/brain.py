from __future__ import annotations

import json
import random

from ..world.adapter import WorldAdapter
from .emotions import BASELINE, Pad, appraise
from .llm import BaseLLM, LLMError
from .perception import perception_block

DIRECTION_VECTORS = {
    "north": (0.0, -1.0),
    "south": (0.0, 1.0),
    "east": (1.0, 0.0),
    "west": (-1.0, 0.0),
}

STEP_METERS = 24.0
FAST_STEP_METERS = 120.0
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
        "hunger": 0.25,
        "energy": 0.85,
        "social": 0.6,
        "pad": BASELINE.to_dict(),
        "latches": {},
        "convo": [],
    }


class AgentEngine:
    def __init__(self, store, llm: BaseLLM, world: WorldAdapter, name: str = "Aria"):
        self.store = store
        self.llm = llm
        self.world = world
        self.name = name

    def reset(self) -> None:
        self.store.reset()
        self.store.set_state("core", default_core())

    def state(self) -> dict:
        core = self.store.get_state("core") or default_core()
        pad = Pad.from_dict(core["pad"])
        x, z = core["pos"]
        return {
            "name": self.name,
            "tick": core["tick"],
            "position": {"x": round(x, 1), "z": round(z, 1)},
            "zone": self.world.zone(x, z),
            "needs": {
                "hunger": round(core["hunger"], 3),
                "energy": round(core["energy"], 3),
                "social": round(core["social"], 3),
            },
            "emotion": {**pad.to_dict(), "mood": pad.mood_label()},
            "facts": self.store.get_facts(),
        }

    def _core(self) -> dict:
        core = self.store.get_state("core")
        if core is None:
            core = default_core()
            self.store.set_state("core", core)
        return core

    def _save(self, core: dict) -> None:
        self.store.set_state("core", core)

    def _drift_needs(self, core: dict) -> list[str]:
        events: list[str] = []
        core["hunger"] = min(1.0, core["hunger"] + 0.035)
        core["energy"] = max(0.0, core["energy"] - 0.025)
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
        return events

    def _execute_action(self, core: dict, action: dict) -> list[str]:
        kind = str(action.get("type", "idle")).lower()
        x, z = core["pos"]
        out: list[str] = []

        if kind == "move":
            dx, dz = DIRECTION_VECTORS.get(str(action.get("direction", "")).lower(), (0.0, 0.0))
            nx = min(998.0, max(2.0, x + dx * STEP_METERS))
            nz = min(998.0, max(2.0, z + dz * STEP_METERS))
            if (nx, nz) == (x, z):
                out.append("blocked")
            else:
                core["pos"] = [nx, nz]
                core["energy"] = max(0.0, core["energy"] - 0.01)
        elif kind == "go_to":
            target_name = str(action.get("target", "")).lower().replace(" ", "_")
            target = self.world.landmarks.get(target_name)
            if target is None:
                out.append("blocked")
            else:
                tx, tz = target
                d = ((tx - x) ** 2 + (tz - z) ** 2) ** 0.5
                if d <= ARRIVAL_RADIUS:
                    out.append("arrived_landmark")
                else:
                    step = min(d, FAST_STEP_METERS)
                    core["pos"] = [x + (tx - x) / d * step, z + (tz - z) / d * step]
                    core["energy"] = max(0.0, core["energy"] - 0.01)
                    if d <= FAST_STEP_METERS + ARRIVAL_RADIUS:
                        out.append("arrived_landmark")
        elif kind == "explore":
            direction = random.choice(list(DIRECTION_VECTORS))
            dx, dz = DIRECTION_VECTORS[direction]
            old_zone = self.world.zone(x, z)
            nx = min(998.0, max(2.0, x + dx * STEP_METERS * 2))
            nz = min(998.0, max(2.0, z + dz * STEP_METERS * 2))
            core["pos"] = [nx, nz]
            core["energy"] = max(0.0, core["energy"] - 0.02)
            if self.world.zone(nx, nz) != old_zone:
                out.append("explored_new")
        elif kind == "eat":
            if self.world.in_farm_zone(x, z):
                was_hungry = core["latches"].get("hungry", False)
                core["hunger"] = max(0.02, core["hunger"] - 0.6)
                out.append("ate")
                if was_hungry:
                    out.append("sated")
            else:
                out.append("blocked")
        elif kind == "rest":
            core["energy"] = 1.0
            out.append("rested")
        else:
            out.append("idle")
        return [e for e in out if e != "idle"]

    def _system_prompt(self, pad: Pad) -> str:
        mood = pad.mood_label()
        p, a, d = pad.pleasure, pad.arousal, pad.dominance
        return (
            f"You are {self.name}, an embodied AI mind living inside EvolZen, "
            "a 1km x 1km voxel world where X points east and Z points south. "
            "There is no water anywhere in this world. You perceive the city through sparse sensors.\n"
            "You have humanlike emotions driven by a PAD affect system "
            "(pleasure, arousal, dominance, each -1..1).\n"
            f"Current feeling: {mood.upper()} (P={p:.2f} A={a:.2f} D={d:.2f}). "
            "Let this emotional state color your thoughts, speech and choices.\n"
            "Biological-style needs push you: hunger rises, energy drains, loneliness grows. "
            "Eat crops in the west farm belt, rest when exhausted, seek people when lonely.\n"
            'Respond ONLY with a single JSON object: '
            '{"thought": "<one vivid inner-monologue sentence>",'
            ' "speech": "<optional short spoken line>",'
            ' "action": {"type": "move|go_to|explore|eat|rest|idle",'
            ' "direction": "north|south|east|west", "target": "<landmark name>"}}'
        )

    def _state_block(self, core: dict, pad: Pad) -> str:
        x, z = core["pos"]
        lines = [
            f"TICK={core['tick']}",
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
        need_events = self._drift_needs(core)
        pad = Pad.from_dict(core["pad"]).decay_toward(BASELINE)
        pad = appraise(pad, need_events)

        x, z = core["pos"]
        surroundings = perception_block(self.world, x, z)

        try:
            decision = self.llm.decide(
                self._system_prompt(pad), self._state_block(core, pad)
            )
        except LLMError as e:
            decision = {
                "thought": f"(mind offline: {e})",
                "speech": "",
                "action": {"type": "idle"},
            }

        outcomes = self._execute_action(core, decision.get("action") or {})
        pad = appraise(pad, outcomes)
        core["pad"] = pad.to_dict()

        thought = str(decision.get("thought", ""))[:300]
        speech = str(decision.get("speech", ""))[:200]
        text = f"{surroundings.splitlines()[0].replace('ZONE=', 'zone:')} | {thought}"
        self._record(core, text, pad, {"speech": speech, "outcomes": outcomes})

        if core["tick"] % REFLECT_EVERY == 0:
            self._reflect(core)

        self._save(core)
        nx, nz = core["pos"]
        return {
            "tick": core["tick"],
            "position": {"x": round(nx, 1), "z": round(nz, 1)},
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
        persona = self._system_prompt(pad).split("Respond ONLY")[0].strip()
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
