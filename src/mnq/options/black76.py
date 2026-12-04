"""Black-76 pricing for options on futures (MNQ options are options on the MNQ future).

T in years (calendar days / 365), sigma annualized, r continuously compounded.
"""
from __future__ import annotations

import math

from scipy.optimize import brentq
from scipy.stats import norm


def _d1d2(F: float, K: float, T: float, sigma: float) -> tuple[float, float]:
    if F <= 0 or K <= 0 or T <= 0 or sigma <= 0:
        raise ValueError("F, K, T, sigma must be > 0")
    sst = sigma * math.sqrt(T)
    d1 = (math.log(F / K) + 0.5 * sst * sst) / sst
    return d1, d1 - sst


def price(F: float, K: float, T: float, sigma: float, is_call: bool, r: float = 0.0) -> float:
    if T <= 0:
        return max(0.0, F - K) if is_call else max(0.0, K - F)
    d1, d2 = _d1d2(F, K, T, sigma)
    df = math.exp(-r * T)
    if is_call:
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))


def delta(F: float, K: float, T: float, sigma: float, is_call: bool, r: float = 0.0) -> float:
    d1, _ = _d1d2(F, K, T, sigma)
    df = math.exp(-r * T)
    return df * norm.cdf(d1) if is_call else -df * norm.cdf(-d1)


def gamma(F: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
    d1, _ = _d1d2(F, K, T, sigma)
    return math.exp(-r * T) * norm.pdf(d1) / (F * sigma * math.sqrt(T))


def vega(F: float, K: float, T: float, sigma: float, r: float = 0.0) -> float:
    """dPrice/dSigma (per 1.00 of vol; divide by 100 for per vol point)."""
    d1, _ = _d1d2(F, K, T, sigma)
    return math.exp(-r * T) * F * norm.pdf(d1) * math.sqrt(T)


def theta(F: float, K: float, T: float, sigma: float, is_call: bool, r: float = 0.0) -> float:
    """dPrice/dt per YEAR of calendar time passing (negative for long options). /365 for per day."""
    d1, _ = _d1d2(F, K, T, sigma)
    decay = -math.exp(-r * T) * F * norm.pdf(d1) * sigma / (2 * math.sqrt(T))
    return decay + r * price(F, K, T, sigma, is_call, r)


def implied_vol(px: float, F: float, K: float, T: float, is_call: bool, r: float = 0.0,
                lo: float = 1e-4, hi: float = 5.0) -> float:
    """Implied volatility by Brent root-finding. Raises if the price violates no-arbitrage bounds."""
    df = math.exp(-r * T)
    intrinsic = df * (max(0.0, F - K) if is_call else max(0.0, K - F))
    upper = df * (F if is_call else K)
    if not intrinsic - 1e-12 <= px < upper:
        raise ValueError(f"price {px} outside no-arbitrage bounds [{intrinsic:.4f}, {upper:.4f})")
    if px - intrinsic < 1e-10:
        return lo
    f = lambda s: price(F, K, T, s, is_call, r) - px
    if f(hi) < 0:
        raise ValueError("implied vol above search bound")
    return brentq(f, lo, hi, xtol=1e-10, maxiter=200)


def strike_for_delta(F: float, T: float, sigma: float, target_abs_delta: float, is_call: bool,
                     r: float = 0.0) -> float:
    """Continuous strike whose |delta| equals target (before rounding to the listed grid)."""
    if not 0 < target_abs_delta < 1:
        raise ValueError("target delta must be in (0, 1)")
    x = target_abs_delta * math.exp(r * T)
    if x >= 1:
        raise ValueError("target delta unreachable")
    d1 = norm.ppf(x) if is_call else -norm.ppf(x)
    sst = sigma * math.sqrt(T)
    return F * math.exp(-d1 * sst + 0.5 * sst * sst)


def price_vec(F, K: float, T: float, sigma: float, is_call: bool, r: float = 0.0):
    """Vectorized Black-76 price over an array of futures prices F."""
    import numpy as np
    F = np.asarray(F, dtype=float)
    if T <= 0:
        return np.maximum(0.0, F - K) if is_call else np.maximum(0.0, K - F)
    sst = sigma * math.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sst * sst) / sst
    d2 = d1 - sst
    df = math.exp(-r * T)
    if is_call:
        return df * (F * norm.cdf(d1) - K * norm.cdf(d2))
    return df * (K * norm.cdf(-d2) - F * norm.cdf(-d1))
