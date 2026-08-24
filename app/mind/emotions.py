from __future__ import annotations

import math
from dataclasses import dataclass


def clamp(v: float, lo: float = -1.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, v))


@dataclass
class Pad:
    pleasure: float
    arousal: float
    dominance: float

    @classmethod
    def neutral(cls) -> "Pad":
        return cls(0.0, 0.0, 0.0)

    @classmethod
    def from_dict(cls, d: dict) -> "Pad":
        return cls(
            float(d.get("pleasure", 0.0)),
            float(d.get("arousal", 0.0)),
            float(d.get("dominance", 0.0)),
        )

    def to_dict(self) -> dict:
        return {
            "pleasure": round(self.pleasure, 4),
            "arousal": round(self.arousal, 4),
            "dominance": round(self.dominance, 4),
        }

    def clamped(self) -> "Pad":
        return Pad(clamp(self.pleasure), clamp(self.arousal), clamp(self.dominance))

    def decay_toward(self, baseline: "Pad", dt: float = 1.0) -> "Pad":
        half_lives = {"pleasure": 10.0, "arousal": 4.0, "dominance": 12.0}
        out = {}
        for axis in ("pleasure", "arousal", "dominance"):
            cur = getattr(self, axis)
            base = getattr(baseline, axis)
            tau = half_lives[axis]
            out[axis] = base + (cur - base) * math.pow(2.0, -dt / tau)
        return Pad(out["pleasure"], out["arousal"], out["dominance"]).clamped()

    def add_impulse(self, p: float, a: float, d: float, intensity: float = 1.0) -> "Pad":
        k = clamp(intensity, 0.0, 2.0)
        return Pad(
            clamp(self.pleasure + p * k),
            clamp(self.arousal + a * k),
            clamp(self.dominance + d * k),
        )

    def mood_label(self) -> str:
        p, a, d = self.pleasure, self.arousal, self.dominance
        if p >= 0.15 and a >= 0.15:
            if p > 0.55 and a > 0.55:
                return "elated"
            return "excited" if d > 0 else "thrilled but uneasy"
        if p >= 0.15 and a < -0.15:
            return "serene"
        if p <= -0.15 and a >= 0.15:
            return "angry" if d > 0.15 else "anxious"
        if p <= -0.15 and a < -0.15:
            return "dejected" if d >= 0 else "helpless"
        if a >= 0.3:
            return "alert"
        if a <= -0.3:
            return "drowsy"
        return "calm"


BASELINE = Pad(0.12, 0.02, 0.08)

APPRAISALS: dict[str, tuple[float, float, float]] = {
    "ate": (0.45, -0.20, 0.15),
    "sated": (0.10, -0.05, 0.05),
    "found_food": (0.30, 0.20, 0.05),
    "harvested": (0.35, 0.25, 0.10),
    "explored_new": (0.18, 0.28, 0.05),
    "arrived_landmark": (0.22, 0.15, 0.08),
    "kind_words": (0.50, 0.25, 0.10),
    "harsh_words": (-0.55, 0.40, -0.20),
    "blocked": (-0.18, 0.22, -0.25),
    "rested": (0.30, -0.45, 0.10),
    "hungry": (-0.30, 0.12, -0.12),
    "exhausted": (-0.28, -0.05, -0.15),
    "lonely": (-0.22, -0.10, -0.18),
    "energized": (0.15, 0.20, 0.05),
}


def appraise(state: Pad, events: list[str], intensity: float = 1.0) -> Pad:
    for e in events:
        impulse = APPRAISALS.get(e)
        if impulse:
            state = state.add_impulse(*impulse, intensity=intensity)
    return state.clamped()
