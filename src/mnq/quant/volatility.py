"""Volatility estimators. All outputs at index t use data <= t only.

See docs/MATH_SPEC.md §5.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np
from scipy.optimize import minimize


def _arr(x) -> np.ndarray:
    a = np.asarray(x, dtype=float)
    if a.ndim != 1:
        raise ValueError("expected 1-D array")
    return a


def log_returns(close) -> np.ndarray:
    c = _arr(close)
    if np.any(c <= 0):
        raise ValueError("prices must be positive")
    return np.diff(np.log(c))


def true_range(high, low, close) -> np.ndarray:
    h, l, c = _arr(high), _arr(low), _arr(close)
    if not (h.size == l.size == c.size):
        raise ValueError("length mismatch")
    prev = np.concatenate([[np.nan], c[:-1]])
    tr = np.nanmax(np.vstack([h - l, np.abs(h - prev), np.abs(l - prev)]), axis=0)
    return tr


def atr(high, low, close, n: int = 14) -> np.ndarray:
    """Wilder ATR. First n-1 values are NaN; value n-1 is SMA seed."""
    if n < 1:
        raise ValueError("n must be >= 1")
    tr = true_range(high, low, close)
    out = np.full(tr.size, np.nan)
    if tr.size < n:
        return out
    out[n - 1] = tr[:n].mean()
    for i in range(n, tr.size):
        out[i] = out[i - 1] + (tr[i] - out[i - 1]) / n
    return out


def realized_vol(returns, window: int) -> np.ndarray:
    """sqrt(sum r^2) over trailing window (not annualized). Aligned to returns index."""
    r = _arr(returns)
    out = np.full(r.size, np.nan)
    if r.size < window:
        return out
    cs = np.concatenate([[0.0], np.cumsum(r * r)])
    out[window - 1:] = np.sqrt(cs[window:] - cs[:-window])
    return out


def annualize(per_period_vol, periods_per_year: float) -> np.ndarray:
    return np.asarray(per_period_vol) * math.sqrt(periods_per_year)


def ewma_vol(returns, lam: float = 0.94, seed_window: int = 30) -> np.ndarray:
    """RiskMetrics EWMA. sigma_t uses returns up to t-1 (forecast for t).

    out[t] is the one-step-ahead forecast of the vol of r[t]; it is known at the end of t-1.
    To get the vol "as of" t (after seeing r[t]) use ewma_vol_now.
    """
    if not 0 < lam < 1:
        raise ValueError("lam must be in (0,1)")
    r = _arr(returns)
    out = np.full(r.size, np.nan)
    if r.size <= seed_window:
        return out
    var = r[:seed_window].var(ddof=1)
    for t in range(seed_window, r.size):
        out[t] = math.sqrt(var)
        var = lam * var + (1 - lam) * r[t] ** 2
    return out


def ewma_vol_now(returns, lam: float = 0.94, seed_window: int = 30) -> np.ndarray:
    """EWMA vol including r[t] (nowcast). Safe for decisions taken at the close of t."""
    r = _arr(returns)
    out = np.full(r.size, np.nan)
    if r.size < seed_window:
        return out
    var = r[:seed_window].var(ddof=1)
    out[seed_window - 1] = math.sqrt(var)
    for t in range(seed_window, r.size):
        var = lam * var + (1 - lam) * r[t] ** 2
        out[t] = math.sqrt(var)
    return out


@dataclass(frozen=True)
class GarchFit:
    omega: float
    alpha: float
    beta: float
    loglik: float
    converged: bool

    @property
    def persistence(self) -> float:
        return self.alpha + self.beta

    @property
    def long_run_var(self) -> float:
        return self.omega / (1 - self.persistence)

    def forecast_var(self, last_return: float, last_var: float, steps: int = 1) -> np.ndarray:
        """h-step-ahead variance forecasts."""
        out = np.empty(steps)
        v = self.omega + self.alpha * last_return ** 2 + self.beta * last_var
        out[0] = v
        for h in range(1, steps):
            v = self.omega + self.persistence * v
            out[h] = v
        return out


def _garch_filter(r: np.ndarray, omega: float, a: float, b: float, v0: float) -> np.ndarray:
    v = np.empty(r.size)
    v[0] = v0
    for t in range(1, r.size):
        v[t] = omega + a * r[t - 1] ** 2 + b * v[t - 1]
    return v


def fit_garch11(returns, demean: bool = True) -> GarchFit:
    """Gaussian MLE GARCH(1,1). Returns are internally scaled for numerical stability.

    Optional model (MATH_SPEC §5). For production you may prefer the `arch` package;
    this implementation has no extra dependency and is tested on simulated data.
    """
    r = _arr(returns)
    if r.size < 100:
        raise ValueError("need >= 100 returns to fit GARCH")
    if demean:
        r = r - r.mean()
    scale = r.std()
    if scale == 0:
        raise ValueError("zero-variance returns")
    z = r / scale
    v0 = z.var()

    def nll(theta):
        omega, a, b = theta
        if omega <= 0 or a < 0 or b < 0 or a + b >= 0.9999:
            return 1e10
        v = _garch_filter(z, omega, a, b, v0)
        if np.any(v <= 0):
            return 1e10
        return 0.5 * np.sum(np.log(2 * np.pi) + np.log(v) + z * z / v)

    best = None
    for a0, b0 in ((0.05, 0.90), (0.10, 0.80), (0.20, 0.60)):
        x0 = np.array([v0 * (1 - a0 - b0), a0, b0])
        res = minimize(nll, x0, method="Nelder-Mead",
                       options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-8})
        if best is None or res.fun < best.fun:
            best = res
    omega, a, b = best.x
    return GarchFit(omega=float(omega * scale ** 2), alpha=float(a), beta=float(b),
                    loglik=float(-best.fun - r.size * math.log(scale)),
                    converged=bool(best.success))


class VolBucket(str, Enum):
    LOW = "LOW"
    NORMAL = "NORMAL"
    HIGH = "HIGH"
    EXTREME = "EXTREME"
    UNKNOWN = "UNKNOWN"


def trailing_percentile(x, window: int, chunk: int = 20_000) -> np.ndarray:
    """Percentile rank of x[t] within x[t-window+1 .. t] (inclusive => no look-ahead).

    Strict: defined only when ALL `window` values are finite, so research and live (which
    see different amounts of history) produce identical values (audit F-07).
    Rank = share of the OTHER window values strictly below x[t]. Vectorized in chunks.
    """
    a = _arr(x)
    out = np.full(a.size, np.nan)
    if window < 2 or a.size < window:
        return out
    from numpy.lib.stride_tricks import sliding_window_view
    W = sliding_window_view(a, window)              # row i covers a[i .. i+window-1]
    for s0 in range(0, W.shape[0], chunk):
        blk = W[s0:s0 + chunk]
        last = blk[:, -1:]
        valid = np.isfinite(blk).all(axis=1)
        rank = (blk[:, :-1] < last).sum(axis=1) / (window - 1)
        out[s0 + window - 1:s0 + window - 1 + blk.shape[0]] = np.where(valid, rank, np.nan)
    return out


def rolling_vol(returns, window: int) -> np.ndarray:
    """Trailing sample std of returns (per period, not annualized)."""
    import pandas as pd
    r = _arr(returns)
    return pd.Series(r).rolling(window).std(ddof=1).to_numpy()


def classify_vol(percentile: float, low: float = 0.20, high: float = 0.80,
                 extreme: float = 0.97) -> VolBucket:
    if percentile is None or math.isnan(percentile):
        return VolBucket.UNKNOWN
    if percentile >= extreme:
        return VolBucket.EXTREME
    if percentile >= high:
        return VolBucket.HIGH
    if percentile < low:
        return VolBucket.LOW
    return VolBucket.NORMAL
