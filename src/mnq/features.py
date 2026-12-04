"""Single feature pipeline shared by research (full history) and live (trailing window).

Audit F-07: both paths call the SAME functions. Live windows must contain at least
FeatureParams.min_bars bars so that recursive estimators (EWMA, Wilder ATR) have forgotten
their seed and the strict percentile window is complete; the parity test enforces this.

Timestamp convention (audit D-01): bar index = bar OPEN time (UTC). A bar's information is
available at  open + bar_length  (its close). Features at bar t are therefore usable at
decision_ts(t) = index[t] + bar_length, never earlier.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from mnq.quant.regime import RegimeState, classify_regime
from mnq.quant.volatility import VolBucket, atr, classify_vol, ewma_vol_now, trailing_percentile

BAR_1M = timedelta(minutes=1)


@dataclass(frozen=True)
class FeatureParams:
    atr_period: int = 14
    ewma_lambda: float = 0.94
    ewma_seed: int = 30
    ewma_warmup: int = 250            # bars for the seed to decay (0.94^250 ~ 2e-7)
    vol_rank_window: int = 390        # ~1 RTH session of 1-min bars
    regime_window: int = 120
    vr_q: int = 5

    @property
    def min_bars(self) -> int:
        return self.ewma_seed + self.ewma_warmup + max(self.vol_rank_window, self.regime_window) + 2


@dataclass(frozen=True)
class FeatureArrays:
    atr: np.ndarray
    ewma_vol: np.ndarray       # aligned to bars (index 0 = NaN)
    vol_pct: np.ndarray


@dataclass(frozen=True)
class Features:
    ts: datetime               # decision time = close of the last bar
    close: float
    atr: float
    ewma_vol: float
    vol_percentile: float
    vol_bucket: VolBucket
    regime: RegimeState

    def to_dict(self) -> dict:
        return {"ts": self.ts.isoformat(), "close": self.close, "atr": self.atr,
                "ewma_vol": self.ewma_vol, "vol_percentile": self.vol_percentile,
                "vol_bucket": self.vol_bucket.value, "regime": self.regime.to_dict()}


def feature_arrays(high, low, close, fp: FeatureParams) -> FeatureArrays:
    c = np.asarray(close, dtype=float)
    a = atr(np.asarray(high, float), np.asarray(low, float), c, fp.atr_period)
    r = np.diff(np.log(c))
    ev = np.concatenate([[np.nan], ewma_vol_now(r, fp.ewma_lambda, fp.ewma_seed)])
    # mask the seed+warm-up period so it never enters a percentile window
    ev_masked = ev.copy()
    ev_masked[: fp.ewma_seed + fp.ewma_warmup] = np.nan
    pct = trailing_percentile(ev_masked, fp.vol_rank_window)
    return FeatureArrays(a, ev_masked, pct)


def regime_at(close: np.ndarray, fa: FeatureArrays, t: int, fp: FeatureParams,
              stale: bool = False) -> tuple[VolBucket, RegimeState]:
    bucket = classify_vol(fa.vol_pct[t])
    lo = t - fp.regime_window
    if lo < 0:
        return bucket, classify_regime(close[: t + 1][:0], bucket, stale=stale)
    reg = classify_regime(close[lo:t + 1], bucket, fa.ewma_vol[lo + 1:t + 1], q=fp.vr_q, stale=stale)
    return bucket, reg


def snapshot(ts: datetime, close: np.ndarray, fa: FeatureArrays, t: int, fp: FeatureParams,
             stale: bool = False) -> Features:
    bucket, reg = regime_at(close, fa, t, fp, stale)
    return Features(ts, float(close[t]), float(fa.atr[t]), float(fa.ewma_vol[t]), float(fa.vol_pct[t]),
                    bucket, reg)
