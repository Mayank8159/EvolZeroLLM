from __future__ import annotations

import math

SPEED_CAP_KMH = 20.0
SPEED_CAP_MPS = SPEED_CAP_KMH * 1000.0 / 3600.0  # ~5.56 m/s

# Time (in in-world seconds) one tick represents. Movement per *tick* must be
# distance that a 20 km/h agent could cover in that real span so the rendered
# walk stays within the speed cap.
TICK_SECONDS = 240.0


def max_distance_per_tick(tick_seconds: float = TICK_SECONDS) -> float:
    """Max meters the agent may travel in one tick without exceeding the cap."""
    return SPEED_CAP_MPS * tick_seconds


def heading_to_degrees(dx: float, dz: float) -> float:
    """Convert a (dx, dz) delta (x east, z south) to a heading in degrees.

    Compass convention: 0 = north (-z), 90 = east (+x), 180 = south (+z),
    270 = west (-x). Mirrors how the 3D free-cam orientates the sprite.
    """
    if abs(dx) < 1e-9 and abs(dz) < 1e-9:
        return 0.0
    # atan2(dx, -dz): 0 at north, increasing clockwise towards east.
    deg = math.degrees(math.atan2(dx, -dz))
    return (deg + 360.0) % 360.0