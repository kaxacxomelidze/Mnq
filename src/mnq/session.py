"""CME Globex session handling for equity-index futures (times in US/Eastern)."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class SessionConfig:
    # entries blocked inside these ET windows (start inclusive, end exclusive)
    blackouts: tuple[tuple[time, time], ...] = (
        (time(16, 50), time(18, 5)),     # pre-halt, daily halt 17:00-18:00, reopen
        (time(9, 29), time(9, 32)),      # cash open auction
    )
    flatten_before: time = time(16, 55)  # force flat before the daily halt


def to_et(ts: datetime) -> datetime:
    if ts.tzinfo is None:
        raise ValueError("timestamps must be timezone-aware (UTC)")
    return ts.astimezone(ET)


def is_market_open(ts: datetime) -> bool:
    """Globex: Sun 18:00 ET -> Fri 17:00 ET, daily halt 17:00-18:00. Holidays not modeled."""
    et = to_et(ts)
    wd, t = et.weekday(), et.time()     # Mon=0 .. Sun=6
    if wd == 5:
        return False
    if wd == 6:
        return t >= time(18, 0)
    if wd == 4 and t >= time(17, 0):
        return False
    return not (time(17, 0) <= t < time(18, 0))


def trading_day(ts: datetime) -> date:
    """Futures trading date: a session that opens at 18:00 ET belongs to the next day."""
    et = to_et(ts)
    d = et.date()
    if et.time() >= time(18, 0):
        d = d + timedelta(days=1)
    while d.weekday() >= 5:
        d = d + timedelta(days=1)
    return d


def session_bucket(ts: datetime) -> str:
    t = to_et(ts).time()
    if time(9, 30) <= t < time(16, 0):
        return "RTH"
    return "ETH"


def entry_allowed(ts: datetime, cfg: SessionConfig = SessionConfig()) -> tuple[bool, str]:
    if not is_market_open(ts):
        return False, "market closed"
    t = to_et(ts).time()
    for start, end in cfg.blackouts:
        if start <= t < end:
            return False, f"session blackout {start}-{end} ET"
    return True, "ok"


def must_flatten(ts: datetime, cfg: SessionConfig = SessionConfig()) -> bool:
    et = to_et(ts)
    return cfg.flatten_before <= et.time() < time(17, 0) or (et.weekday() == 4 and et.time() >= cfg.flatten_before)
