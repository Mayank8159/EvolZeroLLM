import os
from dataclasses import dataclass

DEFAULT_MODELS = {
    "mock": "mock-1",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-3-5-haiku-latest",
    "groq": "llama-3.1-8b-instant",
    "compat": "",
}

DEFAULT_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "anthropic": "https://api.anthropic.com",
}


@dataclass(frozen=True)
class Settings:
    provider: str
    api_key: str
    model: str
    base_url: str
    state_backend: str
    state_path: str
    table_name: str
    region: str
    agent_name: str
    agent_id: str
    world_meta_path: str


def load_settings() -> Settings:
    provider = os.getenv("LLM_PROVIDER", "mock").strip().lower()
    if provider not in DEFAULT_MODELS:
        provider = "mock"
    model = os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODELS[provider]
    base_url = (
        os.getenv("LLM_BASE_URL", "").strip()
        or DEFAULT_BASE_URLS.get(provider, "")
    )
    return Settings(
        provider=provider,
        api_key=os.getenv("LLM_API_KEY", ""),
        model=model,
        base_url=base_url,
        state_backend=os.getenv("STATE_BACKEND", "local").strip().lower(),
        state_path=os.getenv("STATE_PATH", "data/agent_state.db"),
        table_name=os.getenv("TABLE_NAME", ""),
        region=os.getenv("AWS_REGION", "us-east-1"),
        agent_name=os.getenv("AGENT_NAME", "Aria"),
        agent_id=os.getenv("AGENT_ID", "agent-1"),
        world_meta_path=os.getenv("WORLD_META_PATH", "voxel_meta.json"),
    )
