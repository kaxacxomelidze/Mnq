"""SYNTHETIC market data for tests and demos only.

Nothing here represents real MNQ prices. Every frame produced is tagged source='synthetic'.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

import math

import numpy as np
import pandas as pd

from mnq.instrument import MNQ
from mnq.session import is_market_open


def synthetic_bars(n: int = 5000, start_price: float = 20_000.0, sigma_per_bar: float = 0.0006,
                   drift_per_bar: float = 0.0, garch: tuple[float, float] | None = (0.08, 0.90),
                   seed: int = 1, start: datetime | None = None) -> pd.DataFrame:
    """1-minute OHLCV bars from a (GARCH-vol) random walk, prices on the 0.25 tick grid.

    drift_per_bar = 0 gives a market with NO edge by construction; the engine must not trade it.
    """
    rng = np.random.default_rng(seed)
    start = start or datetime(2026, 1, 5, 14, 30, tzinfo=timezone.utc)
    sub = 10                                        # sub-steps per bar for realistic high/low
    var_lr = sigma_per_bar ** 2
    var = var_lr
    closes, highs, lows, opens = [], [], [], []
    price = start_price
    for _ in range(n):
        if garch:
            a, b = garch
            omega = var_lr * (1 - a - b)
        steps = rng.standard_normal(sub) * np.sqrt(var / sub) + drift_per_bar / sub
        path = price * np.exp(np.cumsum(steps))
        o = price
        hi, lo, c = max(o, path.max()), min(o, path.min()), path[-1]
        opens.append(o); highs.append(hi); lows.append(lo); closes.append(c)
        if garch:
            r = np.log(c / o)
            var = omega + a * r * r + b * var
        price = c
    tick = MNQ.tick_size
    q = lambda x: np.round(np.asarray(x) / tick) * tick
    df = pd.DataFrame({"open": q(opens), "high": q(highs), "low": q(lows), "close": q(closes)})
    df["high"] = df[["open", "high", "close"]].max(axis=1)
    df["low"] = df[["open", "low", "close"]].min(axis=1)
    df["volume"] = rng.integers(50, 500, n)
    stamps, ts = [], start
    while len(stamps) < n:                           # only minutes when Globex is open
        if is_market_open(ts):
            stamps.append(ts)
        ts += timedelta(minutes=1)
    df.index = pd.DatetimeIndex(stamps, name="ts")
    df.attrs["source"] = "synthetic"
    return df


def synthetic_option_chains(n_days: int = 200, F0: float = 20_000.0, iv0: float = 0.22, rv: float = 0.16,
                            spread_points: float = 1.0, oi: int = 500, step: float = 50.0, seed: int = 1,
                            start: datetime | None = None, spec=None, min_dte: int = 7, max_dte: int = 80):
    """SYNTHETIC daily option chains (Black-76 mids +/- half spread) for TESTS ONLY.

    Price follows a random walk at `rv`; ATM IV follows a mean-reverting log process around iv0.
    Every weekly expiry between min_dte and max_dte is listed. source='synthetic'.
    """
    from scipy.special import ndtr

    from mnq.options.chain import ET, ContractSpec, OptionChain, OptionQuote

    spec = spec or ContractSpec(version="synthetic", verified=True)
    rng = np.random.default_rng(seed)
    start = start or datetime(2026, 1, 5, 20, 0, tzinfo=timezone.utc)
    F, x = F0, 0.0
    chains = []
    first_exp = (start + timedelta(days=3)).date()
    grid_strikes = np.arange(round(F0 * 0.6 / step) * step, round(F0 * 1.4 / step) * step + 1, step)
    for d in range(n_days):
        ts = start + timedelta(days=d)
        z = rng.standard_normal()
        F = F * math.exp(rv / math.sqrt(365) * z - 0.5 * rv * rv / 365)
        x = 0.95 * x + 0.06 * (-0.7 * z + 0.71 * rng.standard_normal())
        atm = iv0 * math.exp(x)
        F_t = round(F / 0.25) * 0.25
        exps = [first_exp + timedelta(days=7 * k) for k in range(0, (n_days + 120) // 7)]
        exps = [e for e in exps if min_dte <= (e - ts.date()).days <= max_dte]
        quotes = []
        for exp in sorted(set(exps)):
            T = (datetime.combine(exp, spec.expiry_time_et, ET).astimezone(timezone.utc) - ts).total_seconds() / (365 * 86400)
            if T <= 0:
                continue
            centre = round(F_t / step) * step
            ks = grid_strikes                                  # listed strikes persist (fixed grid)
            vols = np.maximum(0.05, atm * (1 + 0.8 * (F_t - ks) / F_t))        # simple negative skew
            sst = vols * math.sqrt(T)
            d1 = (np.log(F_t / ks) + 0.5 * sst * sst) / sst
            d2 = d1 - sst
            for call in (True, False):
                mids = (F_t * ndtr(d1) - ks * ndtr(d2)) if call else (ks * ndtr(-d2) - F_t * ndtr(-d1))
                bids = np.maximum(0.0, np.floor((mids - spread_points / 2) * 4) / 4)
                asks = np.ceil((mids + spread_points / 2) * 4) / 4
                quotes += [OptionQuote(exp, float(k), call, float(bd), float(ak), oi, 20, ts)
                           for k, bd, ak in zip(ks, bids, asks)]
        chains.append(OptionChain(F_t, ts, quotes, spec, source="synthetic"))
    return chains
