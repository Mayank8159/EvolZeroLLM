from __future__ import annotations

from functools import lru_cache

from ..config import load_settings
from ..world.adapter import WorldAdapter
from .brain import AgentEngine
from .llm import make_llm
from .memory import make_memory


@lru_cache(maxsize=1)
def default_engine() -> AgentEngine:
    settings = load_settings()
    store = make_memory(settings)
    llm = make_llm(settings)
    world = WorldAdapter(settings.world_meta_path)
    return AgentEngine(store, llm, world, name=settings.agent_name)


def reset_default_engine() -> None:
    default_engine.cache_clear()
