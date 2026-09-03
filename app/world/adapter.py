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

# Voxel material ids considered walkable (EvolZen walkable substrate).
WALKABLE_IDS = {0, 3, 4, 13}
# Material ids interpreted as crops / food (farm belt).
FOOD_IDS = {4, 13, 7, 8}

# Surface RGB palette for the top-down map (mirrors EvolZen's render_topdown.py).
SURFACE_PALETTE: dict[int, tuple[int, int, int]] = {
    0: (0.15, 0.32, 0.15),    # AIR / background (grass tinge)
    1: (0.35, 0.65, 0.25),    # GRASS
    2: (0.45, 0.30, 0.15),    # DIRT
    3: (0.50, 0.50, 0.50),    # PATH (roads)
    4: (0.40, 0.40, 0.40),    # WALK
    5: (0.75, 0.30, 0.20),    # BRICK
    6: (0.85, 0.80, 0.65),    # VINYL
    7: (0.55, 0.35, 0.15),    # WOOD
    8: (0.35, 0.65, 0.25),    # WATER -> mapped to grass
    9: (0.55, 0.90, 0.80),    # GLASS
    10: (0.15, 0.55, 0.15),   # LEAF
    11: (0.30, 0.15, 0.05),   # TRUNK
    12: (0.40, 0.40, 0.45),   # ROOF
    13: (0.65, 0.65, 0.65),   # CONC
    14: (0.75, 0.75, 0.80),   # METAL
    15: (1.00, 0.90, 0.50),   # LAMP
    16: (0.80, 0.20, 0.20),   # FAB
    17: (0.95, 0.95, 0.95),   # WHITE
    18: (0.95, 0.15, 0.15),   # RED
    19: (0.90, 0.40, 0.80),   # FLOWER
    20: (0.90, 0.85, 0.60),   # SAND
    21: (0.20, 0.30, 0.70),   # CAR
    22: (0.10, 0.10, 0.10),   # TIRE
    23: (0.85, 0.70, 0.15),   # CROPS
}

# Material ids that form standing structures (rendered as 3D blocks).
BUILDING_IDS = {5, 6, 7, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 21, 22, 23}
GROUND_IDS = {0, 1, 2, 3, 4, 8, 13, 20}

SYMBOLS: dict[str, str] = {
    "hospital": "H",
    "school": "S",
    "fire_station": "F",
    "office": "O",
    "market": "M",
    "park": "P",
    "farm_belt": "f",
}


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
        self._surface_cache: tuple | None = None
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
        total = 0
        if isinstance(houses, list):
            total = len(houses)
            for h in houses:
                if isinstance(h, dict):
                    pos = h.get("position") or h.get("pos") or h.get("center")
                    if isinstance(pos, (list, tuple)) and len(pos) >= 2:
                        try:
                            positions.append((float(pos[0]), float(pos[-1])))
                        except (TypeError, ValueError):
                            continue
                elif isinstance(h, (list, tuple)) and len(h) >= 2:
                    # EvolZen meta encodes each house as [x, z, w, d, archetype].
                    try:
                        positions.append((float(h[0]), float(h[1])))
                    except (TypeError, ValueError):
                        continue
        if positions:
            self.house_positions = positions[:200]
            self.house_count = total

    def nearest_house(self, x: float, z: float) -> tuple[float, float] | None:
        """Nearest known house position to (x, z), or None when no house positions
        were loaded from the world meta."""
        if not self.house_positions:
            return None
        return min(
            self.house_positions,
            key=lambda p: math.hypot(p[0] - x, p[1] - z),
        )

    def walkable_near(self, x: float, z: float, max_search: float = 40.0) -> tuple[float, float]:
        """Return a walkable base position at or near (x, z).

        House/landmark footprints are usually a single unwalkable voxel cell, so
        the exact spot may block an agent from arriving. This scans an expanding
        ring around the target for the nearest walkable cell, so the agent always
        has a reachable destination.
        """
        if self.walkable(x, z):
            return (x, z)
        step = 4.0
        ring = 0
        while ring * step <= max_search:
            for dx in range(-ring * int(step), ring * int(step) + 1, int(step)):
                for dz in range(-ring * int(step), ring * int(step) + 1, int(step)):
                    if max(abs(dx), abs(dz)) < (ring - 1) * int(step):
                        continue  # already checked on a tighter ring
                    nx, nz = x + dx, z + dz
                    if 0 <= nx <= WORLD_SIZE and 0 <= nz <= WORLD_SIZE and self.walkable(nx, nz):
                        return (round(nx, 1), round(nz, 1))
            ring += 1
        return (x, z)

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

    def _load_npz(self):
        if self._npz_cache is not None:
            return self._npz_cache
        npz_path = os.getenv("WORLD_NPZ_PATH", "world_voxel_hires.npz")
        if not os.path.isfile(npz_path):
            self._npz_cache = {}
            return self._npz_cache
        import numpy as np

        try:
            data = np.load(npz_path, allow_pickle=True)
            self._npz_cache = {"np": np, "data": data}
        except Exception:
            self._npz_cache = {}
        return self._npz_cache

    def npz_shape(self):
        cache = self._load_npz()
        data = cache.get("data")
        if data is None:
            return None
        try:
            names = getattr(data, "files", None) or []
            if not isinstance(names, (list, tuple)):
                return None
            first = data[names[0]] if names else None
            return {"files": names, "first_shape": list(first.shape)} if first is not None else {"files": names}
        except Exception:
            return None

    def material_at(self, x: float, z: float, y: float = 0.5):
        cache = self._load_npz()
        data = cache.get("data")
        np = cache.get("np")
        if data is None or np is None:
            return None
        try:
            files = list(getattr(data, "files", []) or [])
            res = 0.25
            cx = int(x / res / 32)
            cy = int(y / res / 32)
            cz = int(z / res / 32)
            ix = round(x / res) % 32
            iy = round(y / res) % 32
            iz = round(z / res) % 32
            key = f"c{cx}_{cy}_{cz}"

            chunk = None
            if key in files:
                chunk = data[key]
            elif "chunks" in files:
                chunks = data["chunks"]
                if hasattr(chunks, "get") and key in getattr(chunks, "files", []):
                    chunk = chunks[key]
            if chunk is None:
                cloud = data.get("voxels") or data.get("voxel")
                if cloud is not None:
                    arr = np.asarray(cloud)
                    xx = min(arr.shape[0] - 1, ix)
                    yy = min(arr.shape[1] - 1, iy)
                    zz = min(arr.shape[2] - 1, iz)
                    return int(arr[xx, yy, zz])
                return None
            chunk = np.asarray(chunk)
            return int(chunk[ix, iy, iz])
        except Exception:
            return None

    def surface_material(self, x: float, z: float) -> int | None:
        """Return the highest (topmost) non-air material on the vertical column at
        (x, z), mirroring the world's own top-down surface extraction. None means
        an empty column (open void / unpopulated region).
        """
        cache = self._load_npz()
        data = cache.get("data")
        np = cache.get("np")
        if data is None or np is None:
            return None
        try:
            files = set(getattr(data, "files", []) or [])
            res = 0.25
            cx = int(x / res / 32)
            cz = int(z / res / 32)
            ix = round(x / res) % 32
            iz = round(z / res) % 32
            best = None
            best_y = -1
            for cy in range(5):  # up to 5*32 voxels tall (40m, world WY=160)
                key = f"c{cx}_{cy}_{cz}"
                if key not in files:
                    continue
                chunk = np.asarray(data[key])
                for iy in range(31, -1, -1):
                    m = int(chunk[ix, iy, iz])
                    if m != 0 and cy * 32 + iy > best_y:
                        best = m
                        best_y = cy * 32 + iy
                        break  # top of this chunk, still check higher chunks
            return best
        except Exception:
            return None

    def walkable(self, x: float, z: float, y: float = 0.25) -> bool:
        mat = self.surface_material(x, z)
        if mat is None:
            return True  # empty column / no voxel data -> assume open
        return mat in WALKABLE_IDS

    def has_food(self, x: float, z: float, y: float = 0.25) -> bool:
        mat = self.surface_material(x, z)
        if mat is None:
            return False
        return mat in FOOD_IDS

    def terrain_summary(self, x: float, z: float) -> list[str]:
        """A compact voxel sensing block that gets fed into the LLM's context."""
        if not self._load_npz():
            return []
        lines = []
        probe = self.surface_material(x, z)
        lines.append(f"GROUND_MAT={probe if probe is not None else 'unknown'}")
        lines.append(f"WALKABLE={str(self.walkable(x, z)).lower()}")
        lines.append(f"FOOD_HERE={str(self.has_food(x, z)).lower()}")
        obstacles = []
        for dx, dz, name in [
            (24.0, 0.0, "E"), (-24.0, 0.0, "W"),
            (0.0, 24.0, "S"), (0.0, -24.0, "N"),
        ]:
            if not self.walkable(x + dx, z + dz):
                obstacles.append(name)
        if obstacles:
            lines.append(f"BLOCKED_DIRS={''.join(obstacles)}")
        return lines

    def surface_map(self) -> tuple | None:
        """Reconstruct the top-down 1000x1000 surface-material matrix from the
        voxel world (highest non-air material per column), cached after first pass.
        Returns (material_map, height_map) or None when no .npz is available.
        """
        cache = self._load_npz()
        data = cache.get("data")
        np = cache.get("np")
        if data is None or np is None:
            return None
        if self._surface_cache is not None:
            return self._surface_cache
        cached = self._load_surface_cache()
        if cached is not None:
            self._surface_cache = cached
            return self._surface_cache
        chunk = 32
        uv = 4  # voxels per 1m map pixel
        size = 4000 // uv  # 1000
        height = np.full((size, size), -1, dtype=np.int16)
        mats = np.zeros((size, size), dtype=np.uint8)
        for key in getattr(data, "files", []) or []:
            try:
                arr = np.asarray(data[key])
            except Exception:
                continue
            if arr.shape != (chunk, chunk, chunk):
                continue
            try:
                hx = int(key.split("_")[0][1:]) * chunk
                hy = int(key.split("_")[1]) * chunk
                hz = int(key.split("_")[2]) * chunk
            except (IndexError, ValueError):
                continue
            mask = arr != 0
            if not mask.any():
                continue
            nz = mask.sum(axis=1)          # (x, z) number of voxels
            # highest non-air y per (x,z) column via reversed argmax
            rev = mask[:, ::-1, :]         # (x, rev_y, z)
            ridx = rev.argmax(axis=1)      # (x,z)
            has = nz > 0                   # (x,z)
            topy = (31 - ridx).astype(np.int16) + hy   # global voxel y
            xs, zs = np.nonzero(has)
            # materials at the top y per occupied (x,z)
            top_mm = arr[xs, topy[xs, zs] - hy, zs]
            # map pixel coordinate (downsample by 4). Store as [z_px, x_px]
            # (row = z pixel, column = x pixel) matching standard image layout,
            # so a PNG write treats axis0 as image rows and axis1 as image cols.
            mx = (hx + xs) // uv
            mz = (hz + zs) // uv
            ok = (mx < size) & (mz < size)
            mx, mz, topy, top_mm = mx[ok], mz[ok], topy[xs, zs][ok], top_mm[ok]
            cur = height[mz, mx]
            upd = topy > cur
            hit = (mz[upd], mx[upd])
            height[hit] = topy[upd]
            mats[hit] = top_mm[upd]
        self._surface_cache = (mats, height)
        self._save_surface_cache(mats, height)
        return self._surface_cache

    def _surface_cache_path(self) -> str | None:
        npz_path = os.getenv("WORLD_NPZ_PATH", "world_voxel_hires.npz")
        if not npz_path or not os.path.isfile(npz_path):
            return None
        cache_dir = os.getenv("SURFACE_CACHE_DIR", "data")
        try:
            os.makedirs(cache_dir, exist_ok=True)
        except OSError:
            return None
        import hashlib

        digest = hashlib.md5(os.path.abspath(npz_path).encode()).hexdigest()[:10]
        return os.path.join(cache_dir, f"surface_{digest}.npz")

    def _load_surface_cache(self):
        path = self._surface_cache_path()
        if not path or not os.path.isfile(path):
            return None
        try:
            import numpy as np

            with np.load(path, allow_pickle=False) as z:
                return (z["mats"], z["height"])
        except Exception:
            return None

    def _save_surface_cache(self, mats, height) -> None:
        path = self._surface_cache_path()
        if not path:
            return
        try:
            import numpy as np

            np.savez(path, mats=mats, height=height)
        except Exception:
            pass

    def surface_map_image(
        self, fileobj, format: str = "PNG", scale: int = 1, outline_void: bool = False
    ) -> tuple[int, int]:
        """Write the world surface map as a PNG to `fileobj` (stdlib-only encoder).

        Returns (width, height) of the written image. Without a .npz world it
        draws an empty canvas-sized background.
        """
        import struct
        import zlib

        import numpy as np

        surf = self.surface_map()
        size = 1000
        w = size * scale
        h = size * scale
        if surf is None:
            rgb = np.full((h, w, 3), (20, 24, 24), dtype=np.uint8)
        else:
            mats, _height = surf
            rgb = np.zeros((mats.shape[0], mats.shape[1], 3), dtype=np.uint8)
            for mat_id, (r, g, b) in SURFACE_PALETTE.items():
                mask = mats == mat_id
                rgb[mask] = (int(r * 255), int(g * 255), int(b * 255))
            if scale != 1:
                rgb = np.repeat(np.repeat(rgb, scale, axis=0), scale, axis=1)
            w = rgb.shape[1]
            h = rgb.shape[0]

        def _chunk(tag: bytes, payload: bytes) -> bytes:
            return struct.pack(">I", len(payload)) + tag + payload + struct.pack(">I", zlib.crc32(tag + payload) & 0xFFFFFFFF)

        raw = b"".join(
            b"\x00" + rgb[y].tobytes() for y in range(h)
        )
        png = (
            b"\x89PNG\r\n\x1a\n"
            + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + _chunk(b"IDAT", zlib.compress(raw, 6))
            + _chunk(b"IEND", b"")
        )
        fileobj.write(png)
        return w, h

    def voxel3d(self, cell_m: int = 2, max_bodies: int = 60000) -> dict:
        """Extra-compact voxel description for the Minecraft-style 3D free-cam view.

        Downsamples the 1 m surface map to `cell_m`-metre cells and returns:
          - size: cells along one axis (world meters / cell_m)
          - bodies: a list of [x_cell, z_cell, mat_index, height] for columns that
            form standing structures (capped at max_bodies)
          - palette: material id -> [r, g, b] (0..255) for colouring
        Without a .npz world it returns an empty body list.
        """
        import numpy as np

        surf = self.surface_map()
        base_size = 1000
        size = base_size // cell_m
        if surf is None:
            return {"size": size, "cell_m": cell_m, "bodies": [], "palette": {}}
        mats, _height = surf

        # Downsample by taking the max material id in each cell block (so a
        # building inside a cell is not lost). Index raw map as [z_m, x_m].
        ds = mats[: size * cell_m, : size * cell_m].reshape(
            size, cell_m, size, cell_m
        ).max(axis=(1, 3))
        ds = np.asarray(ds, dtype=np.uint8)

        xs, zs = np.nonzero(ds)
        sel = np.isin(ds[xs, zs], list(BUILDING_IDS))
        xs, zs, vals = xs[sel], zs[sel], ds[xs, zs][sel]
        # Plausible per-material heights in voxel units, vectorized via a lookup.
        height_table = np.zeros(256, dtype=np.uint8)
        for m, h in ((10, 3), (11, 3), (19, 3), (23, 3), (7, 4), (6, 4), (5, 4),
                     (12, 6), (17, 6), (18, 6), (14, 7), (15, 7), (9, 8), (21, 8), (16, 8), (22, 8)):
            height_table[m] = h
        est_height = height_table[vals]
        order = np.argsort(-est_height)  # tall first, so overlap resolves correctly
        bodies = []
        for idx in order[:max_bodies]:
            bodies.append([int(xs[idx]), int(zs[idx]), int(vals[idx]), int(est_height[idx])])
        return {
            "size": size,
            "cell_m": cell_m,
            "bodies": bodies,
            "palette": {
                str(k): [round(r * 255), round(g * 255), round(b * 255)]
                for k, (r, g, b) in SURFACE_PALETTE.items()
            },
        }
