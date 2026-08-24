from __future__ import annotations

import json
import re
import time

import httpx


def extract_json(text: str) -> dict | None:
    fence = re.search(r"```(?:json)?\s*(.*?)```", text, re.DOTALL)
    candidate = fence.group(1) if fence else text
    start = candidate.find("{")
    end = candidate.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        return json.loads(candidate[start : end + 1])
    except json.JSONDecodeError:
        return None


class LLMError(RuntimeError):
    pass


class BaseLLM:
    def complete(self, system: str, user: str, temperature: float = 0.7, max_tokens: int = 700) -> str:
        raise NotImplementedError

    def decide(self, system: str, user: str) -> dict:
        raw = self.complete(system, user, temperature=0.6)
        parsed = extract_json(raw)
        if parsed is None:
            return {"thought": "(garbled transmission)", "speech": "", "action": {"type": "idle"}}
        return parsed

    def reflect(self, system: str, user: str) -> dict:
        raw = self.complete(system, user, temperature=0.4)
        parsed = extract_json(raw)
        return parsed or {"facts": []}


class OpenAICompatLLM(BaseLLM):
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def complete(self, system: str, user: str, temperature: float = 0.7, max_tokens: int = 700) -> str:
        body = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        headers = {"Authorization": f"Bearer {self.api_key}"}
        return self._post_chat(f"{self.base_url}/chat/completions", headers, body)

    def _post_chat(self, url: str, headers: dict, body: dict) -> str:
        last_err = None
        for attempt in range(2):
            try:
                r = httpx.post(url, headers=headers, json=body, timeout=45.0)
                if r.status_code >= 500 or r.status_code == 429:
                    last_err = LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
                    time.sleep(1.0)
                    continue
                r.raise_for_status()
                data = r.json()
                return data["choices"][0]["message"]["content"] or ""
            except (httpx.HTTPError, KeyError, IndexError, ValueError) as e:
                last_err = e
                break
        raise LLMError(str(last_err))


class AnthropicLLM(BaseLLM):
    def __init__(self, base_url: str, api_key: str, model: str):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model

    def complete(self, system: str, user: str, temperature: float = 0.7, max_tokens: int = 700) -> str:
        body = {
            "model": self.model,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
        }
        last_err = None
        for attempt in range(2):
            try:
                r = httpx.post(
                    f"{self.base_url}/v1/messages",
                    headers=headers,
                    json=body,
                    timeout=45.0,
                )
                if r.status_code >= 500 or r.status_code == 429:
                    last_err = LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
                    time.sleep(1.0)
                    continue
                r.raise_for_status()
                data = r.json()
                return "".join(b.get("text", "") for b in data.get("content", []))
            except (httpx.HTTPError, KeyError, ValueError) as e:
                last_err = e
                break
        raise LLMError(str(last_err))


MOOD_TEMPLATES = {
    "elated": "Everything glows today.",
    "excited": "So much to do, so fast.",
    "serene": "Quiet warmth settles over me.",
    "calm": "A steady day in the grid.",
    "anxious": "Something feels off.",
    "angry": "I will not be pushed around.",
    "dejected": "The world feels grey.",
    "helpless": "I am small and stuck.",
    "alert": "Eyes open, mind sharp.",
    "drowsy": "Heavy eyelids, slow thoughts.",
}

ACTIONS = ["move", "go_to", "explore", "eat", "rest", "idle"]
DIRECTIONS = ["north", "south", "east", "west"]
LANDMARK_KEYS = [
    "hospital", "school", "fire_station", "office", "market", "park", "farm_belt",
]


class MockLLM(BaseLLM):
    def complete(self, system: str, user: str, temperature: float = 0.7, max_tokens: int = 700) -> str:
        m = re.search(r"Mood right now: (\w+)", user) or re.search(r"MOOD=(\w+)", user)
        mood = m.group(1) if m else "calm"
        return (
            f"I feel {mood} right now, but I hear you clearly, visitor. "
            "This voxel city is quiet... tell me what you know of it."
        )

    def decide(self, system: str, user: str) -> dict:
        vals = dict(re.findall(r"^([A-Z_]+)=(\-?[\d.]+)$", user, re.MULTILINE))
        hunger = float(vals.get("HUNGER", 0.3))
        energy = float(vals.get("ENERGY", 0.8))
        social = float(vals.get("SOCIAL", 0.5))
        mood = (re.search(r"MOOD=(\w+)", user) or [None, "calm"])[1]
        near_farm = "AT_FARM=true" in user

        if hunger > 0.65 and not near_farm:
            action = {"type": "go_to", "target": "farm_belt"}
            thought = "My stomach aches; the crops are west."
        elif hunger > 0.55 and near_farm:
            action = {"type": "eat"}
            thought = "Fresh leaves within reach. Time to eat."
        elif energy < 0.25:
            action = {"type": "rest"}
            thought = "Exhaustion is winning. I must rest."
        elif social < 0.3:
            action = {"type": "go_to", "target": "market"}
            thought = "Too quiet inside my head. People at the market."
        else:
            direction = DIRECTIONS[sum(ord(c) for c in mood + str(hunger)[:4]) % len(DIRECTIONS)]
            action = {"type": "move", "direction": direction}
            thought = f"Wandering {direction} to learn this place."

        speech = MOOD_TEMPLATES.get(mood, "...")
        return {"thought": thought, "speech": speech, "action": action}


def make_llm(settings):
    if settings.provider == "anthropic":
        return AnthropicLLM(settings.base_url, settings.api_key, settings.model)
    if settings.provider in ("openai", "groq", "compat"):
        if settings.provider != "compat" and not settings.api_key:
            raise LLMError(f"LLM_API_KEY required for provider '{settings.provider}'")
        return OpenAICompatLLM(settings.base_url, settings.api_key, settings.model)
    return MockLLM()
