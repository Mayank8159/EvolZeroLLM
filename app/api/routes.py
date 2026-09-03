from __future__ import annotations

from io import BytesIO
from pathlib import Path

from fastapi import APIRouter, HTTPException
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel

from ..config import load_settings
from ..mind.llm import LLMError
from ..mind.runtime import default_engine

router = APIRouter()

DASHBOARD_PATH = Path(__file__).resolve().parent.parent / "web" / "dashboard.html"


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


@router.get("/rl")
def rl_stats():
    engine = default_engine()
    return {"rl": engine.state()["rl"]}


@router.get("/world/lookup")
def world_lookup(x: float, z: float, y: float = 0.25):
    engine = default_engine()
    mat = engine.world.material_at(x, z, y)
    return {
        "x": x,
        "z": z,
        "y": y,
        "material": mat,
        "walkable": engine.world.walkable(x, z, y),
        "has_food": engine.world.has_food(x, z, y),
        "npz": engine.world.npz_shape(),
    }


@router.post("/reset")
def reset():
    engine = default_engine()
    engine.reset()
    return {"status": "reset", **engine.state()}


@router.get("/map3d")
def map3d(cell_m: int = 2, max_bodies: int = 60000):
    engine = default_engine()
    cell_m = max(1, min(int(cell_m), 8))
    max_bodies = max(100, min(int(max_bodies), 120000))
    return engine.world.voxel3d(cell_m=cell_m, max_bodies=max_bodies)


@router.get("/dashboard")
def dashboard():
    if DASHBOARD_PATH.is_file():
        return HTMLResponse(DASHBOARD_PATH.read_text(encoding="utf-8"))
    return HTMLResponse("<h1>dashboard.html not found</h1>", status_code=404)


@router.get("/map.png")
def map_image(scale: int = 1):
    scale = max(1, min(int(scale), 4))
    engine = default_engine()
    buf = BytesIO()
    width, height = engine.world.surface_map_image(buf, scale=scale)
    return Response(
        content=buf.getvalue(),
        media_type="image/png",
        headers={"Content-Disposition": f'inline; filename="world_{width}x{height}.png"'},
    )


@router.get("/map-info")
def map_info():
    engine = default_engine()
    surf = engine.world.surface_map()
    covered = int((surf[0] > 0).sum()) if surf is not None else 0
    total = 1000 * 1000 if surf is not None else 0
    return {
        "width": 1000,
        "height": 1000,
        "m_per_px": 1.0,
        "covered_px": covered,
        "total_px": total,
        "landmarks": [
            {"name": n, "x": x, "z": z}
            for n, (x, z) in engine.world.landmarks.items()
        ],
        "houses": [list(map(float, p)) for p in engine.world.house_positions],
        "house_count": int(engine.world.house_count or 0),
    }
