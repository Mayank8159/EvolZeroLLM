import os

import numpy as np

from app.world.adapter import WorldAdapter

RES = 0.25


def _make_world(tmp_path):
    # WorldAdapter caches npz per-instance; give each test a fresh instance.
    return WorldAdapter(None)


def _col(x: float, z: float, y: float):
    cx = int(x / RES / 32)
    cy = int(y / RES / 32)
    cz = int(z / RES / 32)
    ix = round(x / RES) % 32
    iy = round(y / RES) % 32
    iz = round(z / RES) % 32
    return cx, cy, cz, ix, iy, iz


def test_npz_material_round_trip(tmp_path):
    npz_path = str(tmp_path / "world.npz")
    cx, cy, cz, ix, iy, iz = _col(2.0, 2.0, 0.5)
    arr = np.zeros((32, 32, 32), dtype=np.int32)
    arr[ix, iy, iz] = 5
    np.savez(npz_path, **{f"c{cx}_{cy}_{cz}": arr})
    os.environ["WORLD_NPZ_PATH"] = npz_path
    try:
        world = _make_world(tmp_path)
        assert world.material_at(2.0, 2.0, 0.5) == 5
        assert world.material_at(1000.0, 1000.0, 0.5) in (None, 0)
    finally:
        os.environ.pop("WORLD_NPZ_PATH", None)


def test_walkable_uses_surface(tmp_path):
    npz_path = str(tmp_path / "world.npz")
    arr = np.zeros((32, 32, 32), dtype=np.int32)
    # A walkable (road) column at (2,2) and an unwalkable (roof) column at (4,4),
    # each sitting on chunk cy=0 with material at its own x/z offset.
    cx, cy, cz, ix, _iy, iz = _col(2.0, 2.0, 0.25)
    arr[ix, 0, iz] = 3  # road
    _cx2, _cy2, _cz2, ix2, _iy2, iz2 = _col(4.0, 4.0, 0.25)
    arr[ix2, 0, iz2] = 12  # roof
    np.savez(npz_path, **{f"c{cx}_{cy}_{cz}": arr})
    os.environ["WORLD_NPZ_PATH"] = npz_path
    try:
        world = _make_world(tmp_path)
        assert world.walkable(2.0, 2.0) is True
        assert world.walkable(4.0, 4.0) is False
    finally:
        os.environ.pop("WORLD_NPZ_PATH", None)


def test_no_npz_falls_back_open(tmp_path):
    os.environ["WORLD_NPZ_PATH"] = str(tmp_path / "does_not_exist.npz")
    try:
        world = _make_world(tmp_path)
        assert world.walkable(50.0, 50.0) is True
        assert world.material_at(50.0, 50.0) is None
        assert world.surface_material(50.0, 50.0) is None
        assert world.terrain_summary(50.0, 50.0) == []
    finally:
        os.environ.pop("WORLD_NPZ_PATH", None)


def test_terrain_summary_reports_material(tmp_path):
    npz_path = str(tmp_path / "world.npz")
    cx, cy, cz, ix, _iy, iz = _col(2.0, 2.0, 0.25)
    arr = np.zeros((32, 32, 32), dtype=np.int32)
    arr[ix, 0, iz] = 12  # unwalkable
    np.savez(npz_path, **{f"c{cx}_{cy}_{cz}": arr})
    os.environ["WORLD_NPZ_PATH"] = npz_path
    try:
        world = _make_world(tmp_path)
        lines = world.terrain_summary(2.0, 2.0)
        joined = "\n".join(lines)
        assert "GROUND_MAT=12" in joined
        assert "WALKABLE=false" in joined
        assert "FOOD_HERE=false" in joined
    finally:
        os.environ.pop("WORLD_NPZ_PATH", None)


def test_surface_map_places_material_at_topmost_column(tmp_path):
    npz_path = str(tmp_path / "world.npz")
    cx, cy, cz, ix, _iy, iz = _col(2.0, 2.0, 0.25)
    arr = np.zeros((32, 32, 32), dtype=np.int32)
    arr[ix, 0, iz] = 3    # ground (low)
    arr[ix, 1, iz] = 12   # roof on top => surface must be 12
    np.savez(npz_path, **{f"c{cx}_{cy}_{cz}": arr})
    os.environ["WORLD_NPZ_PATH"] = npz_path
    try:
        world = _make_world(tmp_path)
        mats, _height = world.surface_map()
        # map is 1m/px indexed [z_m, x_m]; (2,2)m -> mats[2,2]
        assert int(mats[2, 2]) == 12
    finally:
        os.environ.pop("WORLD_NPZ_PATH", None)


def test_surface_map_offsets_chunks_correctly(tmp_path):
    # Two chunks along +x: chunk cx and cx+1. A marker in the rightmost chunk
    # must land near the far-right edge of the map, not the top-left corner.
    cx, cy, cz, _ix, _iy, iz = _col(2.0, 2.0, 0.25)
    arr = np.zeros((32, 32, 32), dtype=np.int32)
    arr[31, 0, iz] = 5  # top-right voxel of chunk cx
    np.savez(
        npz_path := str(tmp_path / "world.npz"),
        **{f"c{cx}_{cy}_{cz}": arr},
    )
    os.environ["WORLD_NPZ_PATH"] = npz_path
    try:
        world = _make_world(tmp_path)
        mats, _h = world.surface_map()
        px = (cx * 32 + 31) // 4
        assert int(mats[2, px]) == 5
    finally:
        os.environ.pop("WORLD_NPZ_PATH", None)


def test_surface_map_image_writes_valid_png(tmp_path):
    npz_path = str(tmp_path / "world.npz")
    cx, cy, cz, ix, _iy, iz = _col(2.0, 2.0, 0.25)
    arr = np.zeros((32, 32, 32), dtype=np.int32)
    arr[ix, 0, iz] = 18  # red (hospital-ish)
    np.savez(npz_path, **{f"c{cx}_{cy}_{cz}": arr})
    os.environ["WORLD_NPZ_PATH"] = npz_path
    try:
        world = _make_world(tmp_path)
        import io as _io

        buf = _io.BytesIO()
        w, h = world.surface_map_image(buf)
        data = buf.getvalue()
        assert w == 1000 and h == 1000
        assert data.startswith(b"\x89PNG\r\n\x1a\n")
        # PNG must contain an IDAT (payload) chunk after IHDR
        assert b"IHDR" in data and b"IDAT" in data
    finally:
        os.environ.pop("WORLD_NPZ_PATH", None)