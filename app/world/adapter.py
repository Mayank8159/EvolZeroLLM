from __future__ import annotations

import json
import math
import os

DEFAULT_LANDMARKS: dict[str, tuple[float, float]] = {
    "hospital": (450.0, 550.0),
    "school": (650.0, 550.0),
    "fire_station": (550.0, 450.0),
    "office": (450.0, 450.0),
    "market": (550.0, 650.0),
    "park": (550.0, 550.0),
    "farm_belt": (80.0, 500.0),
}

WORLD_SIZE = 1000.0


def bearing(dx: float, dz: float) -> str:
    parts = []
    if abs(dx) >= 1.0:
        parts.append("E" if dx > 0 else "W")
    if abs(dz) >= 1.0:
        parts.append("S" if dz > 0 else "N")
    return "".join(parts) if parts else "here"


class WorldAdapter:
    def __init__(self, meta_path: str | None = None):
        self.meta_path = meta_path
        self.landmarks: dict[str, tuple[float, float]] = dict(DEFAULT_LANDMARKS)
        self.house_count: int | None = None
        self.house_positions: list[tuple[float, float]] = []
        self._npz_cache: dict | None = None
        self._load_meta()

    def _load_meta(self) -> None:
        candidates = [self.meta_path] if self.meta_path else ["voxel_meta.json"]
        for path in candidates:
            if path and os.path.isfile(path):
                try:
                    with open(path, "r", encoding="utf-8") as f:
                        meta = json.load(f)
                    self._merge_meta(meta)
                except Exception:
                    pass
                break

    def _merge_meta(self, meta: dict) -> None:
        houses = meta.get("houses") or meta.get("house_registry") or []
        positions: list[tuple[float, float]] = []
        for h in houses if isinstance(houses, list) else []:
            pos = h.get("position") or h.get("pos") or h.get("center")
            if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                try:
                    positions.append((float(pos[0]), float(pos[-1])))
                except (TypeError, ValueError):
                    continue
        if positions:
            self.house_positions = positions[:200]
            self.house_count = len(houses)

    def zone(self, x: float, z: float) -> str:
        if x < 100.0:
            return "west farm belt"
        if 400.0 <= x <= 700.0 and 400.0 <= z <= 700.0:
            return "civic core"
        return "residential sprawl"

    def describe_surroundings(self, x: float, z: float, max_items: int = 4) -> list[str]:
        items: list[str] = []
        for name, (lx, lz) in self.landmarks.items():
            d = math.hypot(lx - x, lz - z)
            items.append((d, f"{name} {d:.0f}m {bearing(lx - x, lz - z)}"))
        near_houses = sorted(
            (math.hypot(hx - x, hz - z), hx, hz)
            for hx, hz in self.house_positions
        )[:3]
        for d, hx, hz in near_houses:
            items.append((d, f"house {d:.0f}m {bearing(hx - x, hz - z)}"))
        items.sort(key=lambda t: t[0])
        return [text for _, text in items[:max_items]]

    def nearest_food_distance(self, x: float, z: float) -> float:
        fx, fz = self.landmarks["farm_belt"]
        return math.hypot(fx - x, fz - z)

    def in_farm_zone(self, x: float, z: float) -> bool:
        return x <= 110.0

    def material_at(self, x: float, z: float, y: float = 0.25):
        npz_path = os.getenv("WORLD_NPZ_PATH", "world_voxel_hires.npz")
        if not os.path.isfile(npz_path):
            return None
        if self._npz_cache is None:
            try:
                import numpy as np

                data = np.load(npz_path)
                self._npz_cache = {"np": np, "data": data}
            except Exception:
                return None
        try:
            np = self._npz_cache["np"]
            data = self._npz_cache["data"]
            res = 0.25
            ci = lambda m: min(31, int(m / res / 32))
            ii = lambda m: min(31, int(round(m / res)) % 32)
            key = f"c{ci(x)}_{ci(z)}_c{ci(y)}".replace("cc", "c")
            chunks = data.get("chunks") or data
            chunk = chunks[key] if key in getattr(chunks, "files", []) else None
            if chunk is None:
                return 0
            return int(chunk[ii(y), ii(x), ii(z)])
        except Exception:
            return None
