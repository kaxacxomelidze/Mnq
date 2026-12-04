"""Build an EdgeStore from historical bars (training window only).

Causality guarantees:
- Features at t use bars <= t (all estimators are trailing).
- Labels at t use bars t+1 .. t+horizon and are only produced if t+horizon lies INSIDE the
  training slice, so nothing beyond `train_end` is ever read (purging by construction).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from mnq.config import Settings
from mnq.decision.engine import EngineParams
from mnq.quant.regime import classify_regime
from mnq.quant.volatility import atr, classify_vol, ewma_vol_now, trailing_percentile
from mnq.research.edge_store import EdgeStore, SetupKey
from mnq.research.labeling import triple_barrier


def historical_features(df: pd.DataFrame, p: EngineParams) -> pd.DataFrame:
    c = df["close"].to_numpy(float)
    a = atr(df["high"].to_numpy(float), df["low"].to_numpy(float), c, p.atr_period)
    r = np.diff(np.log(c))
    ev = np.concatenate([[np.nan], ewma_vol_now(r, p.ewma_lambda)])   # align to bars
    pct = trailing_percentile(ev, p.vol_rank_window)
    regimes = np.full(c.size, "UNKNOWN", dtype=object)
    buckets = np.full(c.size, "UNKNOWN", dtype=object)
    for t in range(p.min_bars, c.size):
        b = classify_vol(pct[t])
        buckets[t] = b.value
        regimes[t] = classify_regime(c[t - p.regime_window:t + 1], b, ev[t - p.regime_window + 1:t + 1],
                                     q=p.vr_q).regime.value
    return pd.DataFrame({"atr": a, "ewma_vol": ev, "vol_pct": pct, "vol_bucket": buckets, "regime": regimes},
                        index=df.index)


def build_edge_store(df: pd.DataFrame, settings: Settings, p: EngineParams = EngineParams(),
                     horizon: int = 30) -> EdgeStore:
    """Label the TRAINING slice `df` and record outcomes per setup.

    Events are NON-OVERLAPPING per (direction, bracket): after an event at t, the next one
    starts only after that trade would have exited. Overlapping triple-barrier labels are
    strongly autocorrelated and would overstate the sample size (false confidence).
    """
    feats = historical_features(df, p)
    store = EdgeStore(settings.stats, settings.costs)
    o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
    a = feats["atr"].to_numpy(float)
    usable = np.zeros(len(df), dtype=bool)
    usable[p.min_bars:] = True
    usable &= feats["regime"].isin(["TRENDING_UP", "TRENDING_DOWN", "RANGING", "NEUTRAL"]).to_numpy()
    for direction in (1, -1):
        for tp_m, sl_m in p.brackets:
            lab = triple_barrier(o, h, l, c, a, direction, tp_m, sl_m, horizon)
            ok = usable & ~np.isnan(lab.label)
            t, n = 0, len(df)
            while t < n:
                if not ok[t]:
                    t += 1
                    continue
                key = SetupKey(direction, feats["regime"].iat[t], feats["vol_bucket"].iat[t], tp_m, sl_m)
                store.record(key, int(lab.label[t]), lab.tp_points[t], lab.sl_points[t], lab.exit_points[t])
                t += 1 + int(lab.bars_held[t])      # next decision after this trade's exit bar
    return store
