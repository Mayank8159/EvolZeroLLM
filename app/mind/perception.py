from __future__ import annotations

import math

from ..world.adapter import WorldAdapter


def perception_block(world: WorldAdapter, x: float, z: float) -> str:
    lines = [f"ZONE={world.zone(x, z)}", f"POS=({x:.0f},{z:.0f})"]
    lines.append(f"AT_FARM={'true' if world.in_farm_zone(x, z) else 'false'}")
    for item in world.describe_surroundings(x, z):
        lines.append(f"NEAR {item}")
    if world.house_count is not None:
        lines.append(f"WORLD houses_registered={world.house_count}")
    lines.extend(world.terrain_summary(x, z))
    return "\n".join(lines)


def distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])
