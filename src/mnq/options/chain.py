"""Option chain from REAL quotes, contract spec, liquidity filters (audit O-02, O-05, O-06, O-10).

Executable prices come ONLY from bid/ask quotes. Model (Black-76) values are used for marks and
implied vols, never as a fill price. A chain older than `max_quote_age_s`, or a spec that has not
been verified against the exchange, blocks trading.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import numpy as np

from mnq.options import black76 as b76

ET = ZoneInfo("America/New_York")


@dataclass(frozen=True)
class ContractSpec:
    """Versioned option contract specification. `verified` must be set True only after checking the
    exchange's official spec page; the version string should cite source and date."""
    root: str = "MNQ"
    underlying: str = "MNQ futures"
    multiplier: float = 2.0
    premium_tick: float = 0.25
    exercise_style: str = "american"     # VERIFY per series (some quarterlies/weeklies differ)
    settlement: str = "futures"          # exercise/assignment delivers a FUTURES position
    expiry_time_et: time = time(16, 0)   # VERIFY per series
    version: str = "unverified-placeholder"
    verified: bool = False

    def to_dict(self) -> dict:
        d = asdict(self)
        d["expiry_time_et"] = self.expiry_time_et.isoformat()
        return d


@dataclass(frozen=True)
class OptionQuote:
    expiry: date
    strike: float
    is_call: bool
    bid: float
    ask: float
    open_interest: int
    volume: int
    ts: datetime

    @property
    def mid(self) -> float:
        return 0.5 * (self.bid + self.ask)

    @property
    def width(self) -> float:
        return self.ask - self.bid


@dataclass(frozen=True)
class LiquidityConfig:
    min_open_interest: int = 50
    min_volume: int = 0
    max_spread_points: float = 3.0
    max_rel_spread: float = 0.35          # (ask - bid) / mid
    max_quote_age_s: float = 15.0
    min_bid_short: float = 0.25           # a short leg must have a real bid


def leg_liquidity_issue(q: OptionQuote | None, short: bool, cfg: LiquidityConfig) -> str | None:
    if q is None:
        return "strike not listed"
    if q.bid < 0 or q.ask <= 0 or q.ask < q.bid:
        return f"invalid quote bid={q.bid} ask={q.ask}"
    if short and q.bid < cfg.min_bid_short:
        return f"short leg bid {q.bid} < {cfg.min_bid_short}"
    if q.open_interest < cfg.min_open_interest:
        return f"OI {q.open_interest} < {cfg.min_open_interest}"
    if q.volume < cfg.min_volume:
        return f"volume {q.volume} < {cfg.min_volume}"
    if q.width > cfg.max_spread_points:
        return f"spread {q.width:g} > {cfg.max_spread_points:g} pts"
    if q.mid > 0 and q.width / q.mid > cfg.max_rel_spread:
        return f"relative spread {q.width / q.mid:.0%} > {cfg.max_rel_spread:.0%}"
    return None


@dataclass
class OptionChain:
    F: float                               # underlying futures price (same timestamp as quotes)
    ts: datetime
    quotes: list[OptionQuote]
    spec: ContractSpec = ContractSpec()
    rate: float = 0.0
    source: str = "unknown"
    _by_key: dict = field(default_factory=dict, init=False, repr=False)
    _smiles: dict = field(default_factory=dict, init=False, repr=False)
    _strikes: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if self.ts.tzinfo is None:
            raise ValueError("chain ts must be timezone-aware")
        self._by_key = {(q.expiry, q.strike, q.is_call): q for q in self.quotes}
        for q in self.quotes:
            self._strikes.setdefault(q.expiry, set()).add(q.strike)
        self._strikes = {e: sorted(v) for e, v in self._strikes.items()}

    # ---------------------------------------------------------------- structure
    def expiries(self) -> list[date]:
        return sorted(self._strikes)

    def strikes(self, expiry: date) -> list[float]:
        return list(self._strikes.get(expiry, []))

    def get(self, expiry: date, strike: float, is_call: bool) -> OptionQuote | None:
        return self._by_key.get((expiry, strike, is_call))

    def expiry_dt(self, expiry: date) -> datetime:
        return datetime.combine(expiry, self.spec.expiry_time_et, ET).astimezone(timezone.utc)

    def T(self, expiry: date, now: datetime | None = None) -> float:
        now = now or self.ts
        return max(0.0, (self.expiry_dt(expiry) - now).total_seconds() / (365.0 * 86400))

    def dte(self, expiry: date, now: datetime | None = None) -> float:
        return self.T(expiry, now) * 365.0

    def age_s(self, now: datetime) -> float:
        return (now - max(q.ts for q in self.quotes)).total_seconds() if self.quotes else math.inf

    def select_expiry(self, target_dte: float, min_dte: float, now: datetime) -> date | None:
        listed = [e for e in self.expiries() if self.dte(e, now) > min_dte]
        return min(listed, key=lambda e: abs(self.dte(e, now) - target_dte)) if listed else None

    # ---------------------------------------------------------------- implied vol
    def iv(self, q: OptionQuote, now: datetime | None = None) -> float | None:
        T = self.T(q.expiry, now)
        if T <= 0 or q.bid <= 0:
            return None
        try:
            return b76.implied_vol(q.mid, self.F, q.strike, T, q.is_call, self.rate)
        except ValueError:
            return None

    def smile(self, expiry: date, now: datetime | None = None,
              strikes: list[float] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """OTM implied vols from mids (puts below F, calls at/above F). Cached per (expiry, now)."""
        ck = (expiry, now, None if strikes is None else tuple(strikes))
        if ck in self._smiles:
            return self._smiles[ck]
        ks, vs = [], []
        for k in (strikes if strikes is not None else self.strikes(expiry)):
            q = self.get(expiry, k, k >= self.F)
            v = self.iv(q, now) if q else None
            if v is not None and math.isfinite(v):
                ks.append(k)
                vs.append(v)
        out = (np.asarray(ks), np.asarray(vs))
        self._smiles[ck] = out
        return out

    def iv_func(self, expiry: date, now: datetime | None = None):
        ks, vs = self.smile(expiry, now)
        if ks.size < 3:
            raise ValueError(f"fewer than 3 usable IVs for {expiry}")
        return lambda k: float(np.interp(k, ks, vs))          # flat extrapolation

    def atm_iv(self, expiry: date, now: datetime | None = None) -> float:
        """Interpolated at F from the 3 listed strikes on each side of the money only (fast)."""
        all_k = self.strikes(expiry)
        i = int(np.searchsorted(all_k, self.F))
        ks, vs = self.smile(expiry, now, all_k[max(0, i - 3):i + 3])
        if ks.size < 2:
            raise ValueError(f"fewer than 2 usable near-the-money IVs for {expiry}")
        return float(np.interp(self.F, ks, vs))


def constant_maturity_atm_iv(chain: OptionChain, now: datetime, days: float = 30.0) -> float:
    """ATM IV interpolated LINEARLY IN TOTAL VARIANCE between the expiries bracketing `days`
    (flat vol beyond the ends). Use this, not a mix of expiries, for IV-rank history."""
    pts = []
    for e in chain.expiries():
        T = chain.T(e, now)
        if T <= 0:
            continue
        try:
            pts.append((T, chain.atm_iv(e, now)))
        except ValueError:
            continue
    if not pts:
        raise ValueError("no usable expiries")
    pts.sort()
    Tt = days / 365.0
    if Tt <= pts[0][0]:
        return pts[0][1]
    if Tt >= pts[-1][0]:
        return pts[-1][1]
    for (T1, v1), (T2, v2) in zip(pts, pts[1:]):
        if T1 <= Tt <= T2:
            w = v1 * v1 * T1 + (v2 * v2 * T2 - v1 * v1 * T1) * (Tt - T1) / (T2 - T1)
            return math.sqrt(w / Tt)
    raise AssertionError("unreachable")
