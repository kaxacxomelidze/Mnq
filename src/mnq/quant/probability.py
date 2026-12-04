"""Closed-form probabilities for arithmetic Brownian motion dX = mu dt + sigma dW.

Used as priors and sanity checks; the trading decision uses empirical first-passage
frequencies. See docs/MATH_SPEC.md §3.
"""
from __future__ import annotations

import math

from scipy.stats import norm


def _check(sigma: float, *pos: float) -> None:
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    if any(v <= 0 for v in pos):
        raise ValueError("barrier distances / horizon must be > 0")


def prob_tp_before_sl(tp: float, sl: float, mu: float, sigma: float) -> float:
    """P(X hits +tp before -sl), X_0 = 0. For a SHORT pass mu -> -mu.

    sigma, mu per unit time (time unit cancels; only k = 2 mu / sigma^2 matters).
    """
    _check(sigma, tp, sl)
    k = 2.0 * mu / sigma ** 2
    if abs(k * (tp + sl)) < 1e-10:
        return sl / (tp + sl)
    # P = (1 - e^{k sl}) / (e^{-k tp} - e^{k sl}); multiply by e^{k tp} for stability:
    # P = (e^{k tp} - e^{k (tp+sl)}) / (1 - e^{k (tp+sl)}) = -expm1 form below
    x = k * (tp + sl)
    if x > 700:          # strongly positive drift: P -> 1 - e^{-k sl}
        return 1.0 - math.exp(-k * sl)
    if x < -700:         # strongly negative drift: P -> e^{k tp}
        return math.exp(k * tp)
    num = math.exp(k * tp) * (-math.expm1(k * sl))
    den = -math.expm1(x)
    p = num / den
    return min(1.0, max(0.0, p))


def prob_up(mu: float, sigma: float, horizon: float) -> float:
    """P(X_T > 0)."""
    _check(sigma, horizon)
    return float(norm.cdf(mu * horizon / (sigma * math.sqrt(horizon))))


def prob_max_exceeds(level: float, mu: float, sigma: float, horizon: float) -> float:
    """P(max_{s<=T} X_s >= level), level > 0."""
    _check(sigma, level, horizon)
    st = sigma * math.sqrt(horizon)
    a = norm.cdf((-level + mu * horizon) / st)
    expo = 2.0 * mu * level / sigma ** 2
    b_cdf = norm.cdf((-level - mu * horizon) / st)
    b = 0.0 if b_cdf == 0.0 else math.exp(min(expo, 700.0) + math.log(b_cdf))
    return float(min(1.0, a + b))


def prob_adverse_excursion(depth: float, mu: float, sigma: float, horizon: float) -> float:
    """P(min_{s<=T} X_s <= -depth) for a LONG; for a SHORT pass mu -> -mu."""
    return prob_max_exceeds(depth, -mu, sigma, horizon)


def prob_stay_in_range(half_width: float, sigma: float, horizon: float, tol: float = 1e-14) -> float:
    """P(|X_s| < c for all s <= T), driftless.

    Two equivalent series; pick the fast-converging one:
      c/(sigma sqrt T) >= 1 : method of images  sum_k (-1)^k [Phi((2k+1)c/s) - Phi((2k-1)c/s)]
      otherwise             : heat-equation eigen series (4/pi) sum (-1)^k/(2k+1) exp(-(2k+1)^2 pi^2 s^2 / 8c^2)
    """
    _check(sigma, half_width, horizon)
    c = half_width
    s = sigma * math.sqrt(horizon)
    total = 0.0
    if c / s >= 1.0:
        k = 0
        while True:
            ks = (0,) if k == 0 else (k, -k)
            term = sum(((-1) ** abs(j)) * (norm.cdf((2 * j + 1) * c / s) - norm.cdf((2 * j - 1) * c / s))
                       for j in ks)
            total += term
            if abs(term) < tol or k > 1000:
                break
            k += 1
    else:
        k = 0
        while True:
            m = 2 * k + 1
            term = ((-1) ** k) / m * math.exp(-(m ** 2) * math.pi ** 2 * s * s / (8 * c * c))
            total += 4.0 / math.pi * term
            if abs(term) < tol or k > 10_000:
                break
            k += 1
    return float(min(1.0, max(0.0, total)))


def shrink_drift(mu_hat: float, t_stat: float) -> float:
    """James-Stein-style shrinkage toward 0; zero unless |t| > 1. See MATH_SPEC §3."""
    if abs(t_stat) <= 1.0:
        return 0.0
    return mu_hat * max(0.0, 1.0 - 1.0 / t_stat ** 2)
