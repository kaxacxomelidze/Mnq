"""CME equity-index futures holiday calendar (audit R-05). Versioned data, not logic.

Policy (conservative by design):
  FULL    : market treated as closed for the whole trading day.
  EARLY   : no new entries for the whole trading day; futures flatten before the early halt.
Dates are US/Eastern calendar dates of the trading day.

VERIFY against the official CME Group holiday calendar each year and bump CALENDAR_VERSION.
Years outside COVERED_YEARS are "unknown": with strict coverage the engine refuses entries.
"""
from __future__ import annotations

from datetime import date, time

CALENDAR_VERSION = "cme-equity-2023-2027.v1"
COVERED_YEARS = range(2023, 2028)
EARLY_HALT_ET = time(13, 0)

FULL: frozenset[date] = frozenset({
    date(2023, 1, 2), date(2023, 4, 7), date(2023, 12, 25),
    date(2024, 1, 1), date(2024, 3, 29), date(2024, 12, 25),
    date(2025, 1, 1), date(2025, 4, 18), date(2025, 12, 25),
    date(2026, 1, 1), date(2026, 4, 3), date(2026, 12, 25),
    date(2027, 1, 1), date(2027, 3, 26), date(2027, 12, 24),
})

EARLY: frozenset[date] = frozenset({
    # 2023
    date(2023, 1, 16), date(2023, 2, 20), date(2023, 5, 29), date(2023, 6, 19), date(2023, 7, 3),
    date(2023, 7, 4), date(2023, 9, 4), date(2023, 11, 23), date(2023, 11, 24),
    # 2024
    date(2024, 1, 15), date(2024, 2, 19), date(2024, 5, 27), date(2024, 6, 19), date(2024, 7, 3),
    date(2024, 7, 4), date(2024, 9, 2), date(2024, 11, 28), date(2024, 11, 29), date(2024, 12, 24),
    # 2025
    date(2025, 1, 9), date(2025, 1, 20), date(2025, 2, 17), date(2025, 5, 26), date(2025, 6, 19),
    date(2025, 7, 3), date(2025, 7, 4), date(2025, 9, 1), date(2025, 11, 27), date(2025, 11, 28),
    date(2025, 12, 24),
    # 2026
    date(2026, 1, 19), date(2026, 2, 16), date(2026, 5, 25), date(2026, 6, 19), date(2026, 7, 3),
    date(2026, 9, 7), date(2026, 11, 26), date(2026, 11, 27), date(2026, 12, 24),
    # 2027
    date(2027, 1, 18), date(2027, 2, 15), date(2027, 5, 31), date(2027, 6, 18), date(2027, 7, 5),
    date(2027, 9, 6), date(2027, 11, 25), date(2027, 11, 26), date(2027, 12, 23),
})


def is_covered(d: date) -> bool:
    return d.year in COVERED_YEARS


def is_full_holiday(d: date) -> bool:
    return d in FULL


def is_early_close(d: date) -> bool:
    return d in EARLY
