"""Build an EdgeStore from historical bars (training window only).

Causality guarantees:
- Features at t come from the SHARED pipeline (mnq.features) using bars <= t.
- The decision time of bar t is index[t] + bar_length (bar index = OPEN time).
- Labels at t use bars t+1 .. t+horizon and exist only if t+horizon lies INSIDE the slice,
  so nothing beyond the slice is ever read (purging by construction).
- Events are NON-OVERLAPPING per (direction, bracket): the next event starts only after the
  previous trade's exit bar (overlapping labels would inflate the sample size).
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterator, Mapping

import numpy as np
import pandas as pd

from mnq.config import Settings
from mnq.decision.engine import EngineParams
from mnq.features import BAR_1M, feature_arrays, regime_at
from mnq.research.edge_store import EdgeStore, SetupKey
from mnq.research.labeling import Event, bracket_points, label_event
from mnq.session import session_bucket


def historical_features(df: pd.DataFrame, p: EngineParams, bar_length: timedelta = BAR_1M) -> pd.DataFrame:
    c = df["close"].to_numpy(float)
    fa = feature_arrays(df["high"].to_numpy(float), df["low"].to_numpy(float), c, p.features)
    regimes = np.full(c.size, "UNKNOWN", dtype=object)
    buckets = np.full(c.size, "UNKNOWN", dtype=object)
    data_ok = np.zeros(c.size, dtype=bool)
    sessions = np.empty(c.size, dtype=object)
    for t in range(c.size):
        ts = df.index[t].to_pydatetime() + bar_length
        sessions[t] = session_bucket(ts) if p.condition_on_session else "ALL"
        if t < p.min_bars - 1:
            continue
        b, reg = regime_at(c, fa, t, p.features)
        buckets[t], regimes[t], data_ok[t] = b.value, reg.regime.value, reg.data_ok
    return pd.DataFrame({"atr": fa.atr, "ewma_vol": fa.ewma_vol, "vol_pct": fa.vol_pct, "vol_bucket": buckets,
                         "regime": regimes, "data_ok": data_ok, "session": sessions}, index=df.index)


@dataclass(frozen=True)
class LabeledEvent:
    t: int
    ts: datetime                 # decision time
    key: SetupKey
    event: Event
    tp_points: float
    sl_points: float
    atr: float


def iter_events(df: pd.DataFrame, settings: Settings, p: EngineParams, feats: pd.DataFrame,
                lo: int = 0, hi: int | None = None, horizon: int | None = None,
                tick_prices: Mapping[int, np.ndarray] | None = None,
                bar_length: timedelta = BAR_1M) -> Iterator[LabeledEvent]:
    """Non-overlapping labeled events with decision bars in [lo, hi). Labels never read past hi
    (an event whose outcome window crosses hi is dropped: purging by construction)."""
    horizon = horizon or p.horizon
    hi = len(df) if hi is None else hi
    o, h, l, c = (df[k].to_numpy(float)[:hi] for k in ("open", "high", "low", "close"))
    a = feats["atr"].to_numpy(float)
    usable = feats["data_ok"].to_numpy() & (feats["regime"] != "UNSTABLE").to_numpy()
    usable &= np.isfinite(a) & (a > 0)
    for direction in (1, -1):
        for tp_m, sl_m in p.brackets:
            t = lo
            while t < hi:
                if not usable[t]:
                    t += 1
                    continue
                tp_pts, sl_pts = bracket_points(a[t], tp_m, sl_m)
                ev = label_event(o, h, l, c, t, direction, tp_pts, sl_pts, horizon,
                                 limit_through_ticks=settings.costs.limit_through_ticks, tick_prices=tick_prices)
                if ev is None:
                    break
                key = SetupKey(direction, feats["regime"].iat[t], feats["vol_bucket"].iat[t],
                               feats["session"].iat[t], tp_m, sl_m)
                yield LabeledEvent(t, df.index[t].to_pydatetime() + bar_length, key, ev, tp_pts, sl_pts, a[t])
                t += 1 + ev.bars_held            # next decision after this trade's exit bar


def record_event(store: EdgeStore, e: LabeledEvent) -> None:
    store.record(e.key, e.event.label, e.tp_points, e.sl_points, e.event.exit_points,
                 ambiguous=e.event.ambiguous, bars_held=e.event.bars_held, mae_points=e.event.mae_points,
                 ts=e.ts, atr_points=e.atr)


def build_edge_store(df: pd.DataFrame, settings: Settings, p: EngineParams = EngineParams(),
                     horizon: int | None = None, store: EdgeStore | None = None,
                     tick_prices: Mapping[int, np.ndarray] | None = None,
                     bar_length: timedelta = BAR_1M) -> EdgeStore:
    """Label the TRAINING slice `df` and record non-overlapping outcomes per setup."""
    feats = historical_features(df, p, bar_length)
    store = store or EdgeStore(settings.stats, settings.costs)
    for e in iter_events(df, settings, p, feats, horizon=horizon, tick_prices=tick_prices, bar_length=bar_length):
        record_event(store, e)
    return store
