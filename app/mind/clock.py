from __future__ import annotations

from datetime import date as _date
from datetime import timedelta

# A full in-world day resets every ~300 ticks (~5 real minutes of autoplay).
# Each tick therefore advances the in-world clock by TICK_SECONDS.
TICK_SECONDS = 240          # 4 in-world minutes per cognitive tick
DAY_SECONDS = 86400         # a full 24h day
BASE_DATE = _date(2000, 1, 1)

SUNRISE = 6 * 3600          # 06:00
SUNSET = 20 * 3600          # 20:00
DEFAULT_START_SECONDS = 8 * 3600  # 08:00

MINUTE = 60


def seconds_to_string(secs: float) -> str:
    """Format seconds-of-day as 'HH:MM'."""
    secs = int(secs) % DAY_SECONDS
    hh = secs // 3600
    mm = (secs % 3600) // MINUTE
    return f"{hh:02d}:{mm:02d}"


def seconds_to_hhmm(secs: float) -> tuple[int, int]:
    secs = int(secs) % DAY_SECONDS
    return secs // 3600, (secs % 3600) // MINUTE


def advance_time(seconds_of_day: int, tick_seconds: int = TICK_SECONDS) -> tuple[int, int]:
    """Advance the clock by tick_seconds, wrapping at a full day.

    Returns (new_seconds_of_day, days_passed).
    """
    total = seconds_of_day + tick_seconds
    days, rem = divmod(total, DAY_SECONDS)
    return rem, days


def is_night(seconds_of_day: int) -> bool:
    """Night is between SUNSET (20:00) and SUNRISE (06:00)."""
    return seconds_of_day >= SUNSET or seconds_of_day < SUNRISE


def day_number_from_days(days: int) -> _date:
    return BASE_DATE + timedelta(days=days)


def date_string(seconds_of_day: int, days: int) -> str:
    return (BASE_DATE + timedelta(days=days)).isoformat()


def clock_state(seconds_of_day: int, days: int) -> dict:
    """Compact clock summary used by /state and tick responses."""
    night = is_night(seconds_of_day)
    hh, mm = seconds_to_hhmm(seconds_of_day)
    phase = "night" if night else ("dawn" if 6 <= hh < 9 else "day" if 9 <= hh < 18 else "dusk")
    return {
        "seconds_of_day": int(seconds_of_day) % DAY_SECONDS,
        "clock": seconds_to_string(seconds_of_day),
        "hh": hh,
        "mm": mm,
        "day_elapsed": days,
        "date": date_string(seconds_of_day, days),
        "is_night": night,
        "phase": phase,
    }