"""Statistical market regime detection. See docs/MATH_SPEC.md §7."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from enum import Enum

import numpy as np

from mnq.quant.volatility import VolBucket


class Regime(str, Enum):
    TRENDING_UP = "TRENDING_UP"
    TRENDING_DOWN = "TRENDING_DOWN"
    RANGING = "RANGING"
    NEUTRAL = "NEUTRAL"
    UNSTABLE = "UNSTABLE"
    UNKNOWN = "UNKNOWN"


def variance_ratio(returns, q: int) -> tuple[float, float]:
    """Lo-MacKinlay variance ratio with heteroskedasticity-robust z* statistic.

    Returns (VR, z*). VR > 1 => positive autocorrelation (trend persistence).
    """
    r = np.asarray(returns, dtype=float)
    n = r.size
    if q < 2 or n < 4 * q:
        raise ValueError("need q >= 2 and at least 4q returns")
    mu = r.mean()
    d = r - mu
    ss = (d * d).sum()
    if ss == 0:
        return 1.0, 0.0
    var_a = ss / (n - 1)
    # overlapping q-period sums
    cs = np.concatenate([[0.0], np.cumsum(r)])
    qsum = cs[q:] - cs[:-q]                       # length n-q+1
    m = q * (n - q + 1) * (1 - q / n)
    var_c = ((qsum - q * mu) ** 2).sum() / m
    vr = var_c / var_a
    d2 = d * d
    theta = 0.0
    for j in range(1, q):
        delta = n * (d2[j:] * d2[:-j]).sum() / ss ** 2
        theta += (2 * (q - j) / q) ** 2 * delta
    z = (vr - 1) / math.sqrt(theta / n) if theta > 0 else 0.0   # Var(VR) ~ theta/n
    return float(vr), float(z)


def efficiency_ratio(close) -> float:
    """Kaufman efficiency ratio over the whole array: net move / path length, in [0,1]."""
    c = np.asarray(close, dtype=float)
    if c.size < 2:
        raise ValueError("need >= 2 prices")
    path = np.abs(np.diff(c)).sum()
    return float(abs(c[-1] - c[0]) / path) if path > 0 else 0.0


def newey_west_mean_tstat(returns, lags: int | None = None) -> float:
    """t-stat of the mean return with Newey-West (Bartlett) HAC standard error."""
    r = np.asarray(returns, dtype=float)
    n = r.size
    if n < 10:
        raise ValueError("need >= 10 returns")
    if lags is None:
        lags = int(math.floor(4 * (n / 100) ** (2 / 9)))
    d = r - r.mean()
    s = (d * d).sum() / n
    for l in range(1, lags + 1):
        w = 1 - l / (lags + 1)
        s += 2 * w * (d[l:] * d[:-l]).sum() / n
    if s <= 0:
        return 0.0
    se = math.sqrt(s / n)
    return float(r.mean() / se)


def vol_of_vol_z(vol_series, window: int = 20) -> float:
    """z-score of the latest change in log vol vs trailing changes (data <= t only)."""
    v = np.asarray(vol_series, dtype=float)
    v = v[~np.isnan(v)]
    if v.size < window + 2 or np.any(v <= 0):
        return 0.0
    dl = np.diff(np.log(v))
    hist, last = dl[-window - 1:-1], dl[-1]
    sd = hist.std(ddof=1)
    return float((last - hist.mean()) / sd) if sd > 0 else 0.0


@dataclass(frozen=True)
class RegimeState:
    regime: Regime
    vr: float
    vr_z: float
    efficiency: float
    trend_t: float
    vol_bucket: VolBucket
    vol_of_vol_z: float
    reasons: tuple[str, ...]

    def to_dict(self) -> dict:
        d = asdict(self)
        d["regime"] = self.regime.value
        d["vol_bucket"] = self.vol_bucket.value
        return d


@dataclass(frozen=True)
class RegimeThresholds:
    trend_t: float = 2.5
    vr_z: float = 1.96
    range_t: float = 1.0
    range_er: float = 0.2
    vov_z: float = 3.0


def classify_regime(close, vol_bucket: VolBucket, vol_series=None, q: int = 5,
                    stale: bool = False, th: RegimeThresholds = RegimeThresholds()) -> RegimeState:
    """Classify the regime from a trailing window of closes (last element = now)."""
    c = np.asarray(close, dtype=float)
    reasons: list[str] = []
    if stale:
        return RegimeState(Regime.UNSTABLE, math.nan, math.nan, math.nan, math.nan,
                           vol_bucket, math.nan, ("data stale",))
    if c.size < 4 * q + 1 or np.any(c <= 0) or np.any(np.isnan(c)):
        return RegimeState(Regime.UNKNOWN, math.nan, math.nan, math.nan, math.nan,
                           vol_bucket, math.nan, ("insufficient or invalid data",))
    r = np.diff(np.log(c))
    vr, vz = variance_ratio(r, q)
    er = efficiency_ratio(c)
    tt = newey_west_mean_tstat(r)
    vov = vol_of_vol_z(vol_series) if vol_series is not None else 0.0

    if vol_bucket is VolBucket.EXTREME:
        reasons.append("volatility in EXTREME bucket")
    if abs(vov) > th.vov_z:
        reasons.append(f"vol-of-vol shock z={vov:.2f}")
    if reasons:
        regime = Regime.UNSTABLE
    elif abs(tt) > th.trend_t and vz > th.vr_z:
        regime = Regime.TRENDING_UP if tt > 0 else Regime.TRENDING_DOWN
        reasons.append(f"drift t={tt:.2f} and VR z*={vz:.2f} significant")
    elif vz < -th.vr_z or (abs(tt) < th.range_t and er < th.range_er):
        regime = Regime.RANGING
        reasons.append(f"mean reversion (VR z*={vz:.2f}) or no drift with low ER={er:.2f}")
    else:
        regime = Regime.NEUTRAL
        reasons.append("no statistically significant trend or mean reversion")
    return RegimeState(regime, vr, vz, er, tt, vol_bucket, vov, tuple(reasons))
