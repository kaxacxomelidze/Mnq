"""Probability calibration (audit F-04, spec Phase 3).

A probability is only meaningful if, across many comparable situations, events predicted at
~70% happen ~70% of the time OUT OF SAMPLE. This module measures that.

  brier, log_loss            proper scoring rules (lower = better)
  brier_skill                vs climatology (the base rate); > 0 means better than base rate
  reliability                bins of predicted vs observed frequency with Wilson CIs
  ece                        expected calibration error (count-weighted |obs - pred|)
  calibration_slope          logistic recalibration slope/intercept (slope < 1 = overconfident)
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize

from mnq.quant.stats import wilson_interval


def _check(p, y) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(p, dtype=float)
    y = np.asarray(y, dtype=float)
    if p.shape != y.shape or p.ndim != 1:
        raise ValueError("p and y must be 1-D arrays of equal length")
    if p.size == 0:
        raise ValueError("empty input")
    if np.any((p < 0) | (p > 1)) or np.any((y != 0) & (y != 1)):
        raise ValueError("p must be in [0,1] and y in {0,1}")
    return p, y


def brier(p, y) -> float:
    p, y = _check(p, y)
    return float(np.mean((p - y) ** 2))


def log_loss(p, y, eps: float = 1e-12) -> float:
    p, y = _check(p, y)
    q = np.clip(p, eps, 1 - eps)
    return float(-np.mean(y * np.log(q) + (1 - y) * np.log(1 - q)))


def brier_skill(p, y) -> float:
    p, y = _check(p, y)
    base = y.mean()
    ref = np.mean((base - y) ** 2)
    return float(1 - brier(p, y) / ref) if ref > 0 else 0.0


@dataclass(frozen=True)
class ReliabilityBin:
    lo: float
    hi: float
    n: int
    p_mean: float
    observed: float
    ci_lo: float
    ci_hi: float


def reliability(p, y, n_bins: int = 10, strategy: str = "quantile", alpha: float = 0.05) -> list[ReliabilityBin]:
    p, y = _check(p, y)
    if strategy == "uniform":
        edges = np.linspace(0, 1, n_bins + 1)
    elif strategy == "quantile":
        edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
        edges[0], edges[-1] = 0.0, 1.0
    else:
        raise ValueError("strategy must be 'uniform' or 'quantile'")
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    out = []
    for b in range(len(edges) - 1):
        m = idx == b
        n = int(m.sum())
        if n == 0:
            continue
        wins = int(y[m].sum())
        lo, hi = wilson_interval(wins, n, alpha)
        out.append(ReliabilityBin(float(edges[b]), float(edges[b + 1]), n, float(p[m].mean()),
                                  wins / n, lo, hi))
    return out


def ece(p, y, n_bins: int = 10, strategy: str = "quantile") -> float:
    p, y = _check(p, y)
    bins = reliability(p, y, n_bins, strategy)
    return float(sum(b.n * abs(b.observed - b.p_mean) for b in bins) / p.size)


def calibration_slope(p, y, eps: float = 1e-6) -> tuple[float, float]:
    """Fit y ~ Bernoulli(sigmoid(a + b*logit(p))). Perfect calibration: a=0, b=1."""
    p, y = _check(p, y)
    x = np.log(np.clip(p, eps, 1 - eps) / (1 - np.clip(p, eps, 1 - eps)))

    def nll(theta):
        z = theta[0] + theta[1] * x
        return float(np.sum(np.logaddexp(0, z) - y * z))

    res = minimize(nll, np.array([0.0, 1.0]), method="BFGS")
    return float(res.x[0]), float(res.x[1])


@dataclass(frozen=True)
class CalibrationReport:
    n: int
    base_rate: float
    mean_prediction: float
    brier: float
    brier_skill: float
    log_loss: float
    log_loss_baseline: float
    ece: float
    intercept: float
    slope: float
    bins: list[ReliabilityBin]

    def to_dict(self) -> dict:
        return asdict(self)

    def verdict(self, max_ece: float = 0.05) -> str:
        if self.n < 100:
            return "INSUFFICIENT_DATA"
        if self.ece <= max_ece and 0.7 <= self.slope <= 1.3 and self.log_loss <= self.log_loss_baseline:
            return "CALIBRATED"
        return "MISCALIBRATED"


def calibration_report(p, y, n_bins: int = 10) -> CalibrationReport:
    p, y = _check(p, y)
    base = float(y.mean())
    a, b = calibration_slope(p, y) if 0 < base < 1 else (math.nan, math.nan)
    return CalibrationReport(
        n=int(p.size), base_rate=base, mean_prediction=float(p.mean()), brier=brier(p, y),
        brier_skill=brier_skill(p, y), log_loss=log_loss(p, y),
        log_loss_baseline=log_loss(np.full_like(p, min(max(base, 1e-6), 1 - 1e-6)), y),
        ece=ece(p, y, n_bins), intercept=a, slope=b, bins=reliability(p, y, n_bins))
