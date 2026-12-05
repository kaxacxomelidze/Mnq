"""Realized-volatility forecasting for the options engine (audit O-07).

HAR-RV (Corsi 2009) on LOG daily realized variance:
    log RV_(t+1..t+h avg) = b0 + b_d log RV_d + b_w log RV_w(5) + b_m log RV_m(22) + e
Forecast variance = exp(fit + s^2/2) (lognormal bias correction). The regression residual sd s
gives a forecast-uncertainty band; the options engine stresses with the UPPER band, not a fixed
multiplier. Validation: rolling out-of-sample QLIKE and MSE against the naive 22-day mean.
Daily RV is the sum of squared INTRADAY 1-minute log returns (overnight/halt gaps excluded);
annualized with 252 trading days.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from scipy.stats import norm

from mnq.session import trading_day


def daily_realized_variance(df: pd.DataFrame, max_gap_minutes: int = 5) -> pd.Series:
    c = df["close"].to_numpy(float)
    r = np.diff(np.log(c))
    idx = df.index
    dt = (idx[1:] - idx[:-1]).total_seconds() / 60.0
    days = np.array([trading_day(t.to_pydatetime()) for t in idx[1:]])
    prev_days = np.array([trading_day(t.to_pydatetime()) for t in idx[:-1]])
    ok = (dt <= max_gap_minutes) & (days == prev_days)
    s = pd.Series(r[ok] ** 2, index=days[ok])
    return s.groupby(level=0).sum().rename("rv")


def _design(log_rv: np.ndarray, t: int) -> np.ndarray:
    return np.array([1.0, log_rv[t], log_rv[t - 4:t + 1].mean(), log_rv[t - 21:t + 1].mean()])


@dataclass(frozen=True)
class RVForecast:
    sigma_annual: float           # point forecast of realized vol over the horizon
    sigma_hi_annual: float        # one-sided upper band at level `alpha`
    horizon_days: int
    alpha: float
    resid_sd_log: float
    n_obs: int
    coef: tuple[float, ...]
    method: str = "HAR-logRV"

    def to_dict(self) -> dict:
        return asdict(self)

    @property
    def stress_factor(self) -> float:
        return self.sigma_hi_annual / self.sigma_annual


def _fit(rv: np.ndarray, horizon: int, end: int | None = None) -> tuple[np.ndarray, float, int]:
    lrv = np.log(np.maximum(rv, 1e-20))
    end = len(rv) if end is None else end
    X, y = [], []
    for t in range(21, end - horizon):
        X.append(_design(lrv, t))
        y.append(math.log(np.mean(rv[t + 1:t + 1 + horizon])))
    X, y = np.asarray(X), np.asarray(y)
    if len(y) < 60:
        raise ValueError("need >= 60 usable days for HAR")
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ beta
    s = float(resid.std(ddof=X.shape[1]))
    return beta, s, len(y)


def har_forecast(rv_daily, horizon: int = 24, alpha: float = 0.10) -> RVForecast:
    rv = np.asarray(rv_daily, dtype=float)
    beta, s, n = _fit(rv, horizon)
    lrv = np.log(np.maximum(rv, 1e-20))
    mu = float(_design(lrv, len(rv) - 1) @ beta)
    var = math.exp(mu + 0.5 * s * s)
    var_hi = math.exp(mu + norm.ppf(1 - alpha) * s)
    return RVForecast(math.sqrt(252 * var), max(math.sqrt(252 * var), math.sqrt(252 * var_hi)), horizon, alpha,
                      s, n, tuple(float(b) for b in beta))


def qlike(realized: np.ndarray, forecast: np.ndarray) -> float:
    q = np.asarray(realized) / np.asarray(forecast)
    return float(np.mean(q - np.log(q) - 1))


def evaluate_har(rv_daily, horizon: int = 24, min_train: int = 250, step: int = 5) -> dict:
    """Rolling OOS comparison: HAR vs naive trailing-22-day mean. Lower QLIKE/MSE is better."""
    rv = np.asarray(rv_daily, dtype=float)
    lrv = np.log(np.maximum(rv, 1e-20))
    real, f_har, f_naive = [], [], []
    for t in range(min_train, len(rv) - horizon, step):
        beta, s, _ = _fit(rv, horizon, end=t + 1)
        f_har.append(math.exp(float(_design(lrv, t) @ beta) + 0.5 * s * s))
        f_naive.append(rv[t - 21:t + 1].mean())
        real.append(rv[t + 1:t + 1 + horizon].mean())
    real, f_har, f_naive = map(np.asarray, (real, f_har, f_naive))
    if real.size < 10:
        raise ValueError("not enough data for OOS evaluation")
    return {"n": int(real.size),
            "qlike_har": qlike(real, f_har), "qlike_naive": qlike(real, f_naive),
            "mse_har": float(np.mean((real - f_har) ** 2)), "mse_naive": float(np.mean((real - f_naive) ** 2)),
            "har_better_qlike": qlike(real, f_har) < qlike(real, f_naive)}
