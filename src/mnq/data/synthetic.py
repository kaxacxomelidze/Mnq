"""SYNTHETIC market data for tests and demos only.

Nothing here represents real MNQ prices. Every frame produced is tagged source='synthetic'.
"""
from __future__ import annotations

from datetime import datetime, timedelta, timezone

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
