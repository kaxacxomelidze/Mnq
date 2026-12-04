"""CME Globex session handling for equity-index futures (times in US/Eastern).

Session policy differs per engine (audit R-05):
  futures : no entries in blackouts/holidays/early-close days; flatten before the daily halt
  options : same entry rules, but positions are held across days (flatten_daily=False)
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from mnq import calendar as cal

ET = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class SessionConfig:
    # entries blocked inside these ET windows (start inclusive, end exclusive)
    blackouts: tuple[tuple[time, time], ...] = (
        (time(16, 50), time(18, 5)),     # pre-halt, daily halt 17:00-18:00, reopen
        (time(9, 29), time(9, 32)),      # cash open auction
    )
    flatten_daily: bool = True           # futures: True; options: False
    flatten_before: time = time(16, 55)  # force flat before the daily halt
    early_close_flatten: time = time(12, 45)
    require_calendar_coverage: bool = True


FUTURES_SESSION = SessionConfig()
OPTIONS_SESSION = SessionConfig(flatten_daily=False)


def to_et(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware (UTC)")
    return ts.astimezone(ET)


def trading_day(ts: datetime) -> date:
    """Futures trading date: a session that opens at 18:00 ET belongs to the next day."""
    et = to_et(ts)
    d = et.date()
    if et.time() >= time(18, 0):
        d = d + timedelta(days=1)
    while d.weekday() >= 5:
        d = d + timedelta(days=1)
    return d


def is_market_open(ts: datetime) -> bool:
    """Globex: Sun 18:00 ET -> Fri 17:00 ET, daily halt 17:00-18:00, full holidays closed,
    early-close days halted from 13:00 ET."""
    et = to_et(ts)
    wd, t = et.weekday(), et.time()     # Mon=0 .. Sun=6
    if wd == 5:
        return False
    if wd == 6 and t < time(18, 0):
        return False
    if wd == 4 and t >= time(17, 0):
        return False
    if time(17, 0) <= t < time(18, 0):
        return False
    td = trading_day(ts)
    if cal.is_full_holiday(td):
        return False
    if cal.is_early_close(td) and et.date() == td and t >= cal.EARLY_HALT_ET:
        return False
    return True


def session_bucket(ts: datetime) -> str:
    """Intraday bucket used to condition statistics (audit F-09)."""
    t = to_et(ts).time()
    if time(9, 30) <= t < time(10, 30):
        return "RTH_OPEN"
    if time(10, 30) <= t < time(15, 0):
        return "RTH_MID"
    if time(15, 0) <= t < time(16, 0):
        return "RTH_CLOSE"
    return "ETH"


def entry_allowed(ts: datetime, cfg: SessionConfig = FUTURES_SESSION) -> tuple[bool, str]:
    td = trading_day(ts)
    if cfg.require_calendar_coverage and not cal.is_covered(td):
        return False, f"holiday calendar {cal.CALENDAR_VERSION} does not cover {td.year}"
    if not is_market_open(ts):
        return False, "market closed"
    if cal.is_early_close(td):
        return False, f"early-close day {td.isoformat()}: no new entries"
    t = to_et(ts).time()
    for start, end in cfg.blackouts:
        if start <= t < end:
            return False, f"session blackout {start}-{end} ET"
    return True, "ok"


def must_flatten(ts: datetime, cfg: SessionConfig = FUTURES_SESSION) -> bool:
    if not cfg.flatten_daily:
        return False
    et = to_et(ts)
    td = trading_day(ts)
    if cal.is_early_close(td) and et.date() == td and et.time() >= cfg.early_close_flatten:
        return True
    return cfg.flatten_before <= et.time() < time(17, 0) or (et.weekday() == 4 and et.time() >= cfg.flatten_before)
