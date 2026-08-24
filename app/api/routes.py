from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from ..config import load_settings
from ..mind.llm import LLMError
from ..mind.runtime import default_engine

router = APIRouter()


class ChatRequest(BaseModel):
    text: str


@router.get("/health")
def health():
    settings = load_settings()
    return {
        "status": "ok",
        "service": "evolzero-mind",
        "provider": settings.provider,
        "model": settings.model,
        "backend": settings.state_backend,
    }


@router.get("/state")
def state():
    engine = default_engine()
    try:
        return engine.state()
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/tick")
def tick():
    engine = default_engine()
    try:
        return engine.tick()
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat")
def chat(req: ChatRequest):
    if not req.text.strip():
        raise HTTPException(status_code=422, detail="text must not be empty")
    engine = default_engine()
    try:
        return engine.chat(req.text.strip())
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/memories")
def memories(limit: int = 20):
    engine = default_engine()
    limit = max(1, min(limit, 100))
    return {"memories": engine.store.recent_events(limit)}


@router.post("/reset")
def reset():
    engine = default_engine()
    engine.reset()
    return {"status": "reset", **engine.state()}
