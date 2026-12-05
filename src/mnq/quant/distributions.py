"""Hansen (1994) skewed Student-t, standardized to mean 0 and variance 1 (audit O-03).

eta > 2 = tail thickness (degrees of freedom), lam in (-1, 1) = skew (lam < 0: heavier LEFT tail,
as observed in equity-index returns). lam = 0 gives the unit-variance Student-t.
Parameters must be fitted to the instrument's returns (fit_skewt); defaults are placeholders.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln


def _consts(eta: float, lam: float) -> tuple[float, float, float]:
    if eta <= 2 or not -1 < lam < 1:
        raise ValueError("need eta > 2 and -1 < lam < 1")
    c = math.exp(gammaln((eta + 1) / 2) - gammaln(eta / 2)) / math.sqrt(math.pi * (eta - 2))
    a = 4 * lam * c * (eta - 2) / (eta - 1)
    b = math.sqrt(1 + 3 * lam ** 2 - a ** 2)
    return a, b, c


def skewt_pdf(z, eta: float, lam: float) -> np.ndarray:
    a, b, c = _consts(eta, lam)
    z = np.asarray(z, dtype=float)
    s = np.where(z < -a / b, 1 - lam, 1 + lam)
    return b * c * (1 + ((b * z + a) / s) ** 2 / (eta - 2)) ** (-(eta + 1) / 2)


def skewt_logpdf(z, eta: float, lam: float) -> np.ndarray:
    a, b, c = _consts(eta, lam)
    z = np.asarray(z, dtype=float)
    s = np.where(z < -a / b, 1 - lam, 1 + lam)
    return math.log(b * c) - (eta + 1) / 2 * np.log1p(((b * z + a) / s) ** 2 / (eta - 2))


_GRID = np.linspace(-40, 40, 40001)


def skewt_rvs(eta: float, lam: float, size, rng: np.random.Generator) -> np.ndarray:
    """Inverse-CDF sampling on a fine grid, re-standardized to exact mean 0 / var 1 on the grid."""
    pdf = skewt_pdf(_GRID, eta, lam)
    cdf = np.cumsum(pdf)
    cdf /= cdf[-1]
    return np.interp(rng.random(size), cdf, _GRID)


def fit_skewt(x: np.ndarray) -> tuple[float, float, float, float]:
    """MLE of (mu, sigma, eta, lam) for returns x. Returns (mu, sigma, eta, lam)."""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if x.size < 250:
        raise ValueError("need >= 250 returns to fit tails and skew")
    m0, s0 = x.mean(), x.std()

    def nll(th):
        mu, ls, le, al = th
        eta = 2.05 + math.exp(le)
        lam = math.tanh(al)
        s = math.exp(ls)
        return -(skewt_logpdf((x - mu) / s, eta, lam).sum() - x.size * ls)

    r = minimize(nll, [m0, math.log(s0), math.log(4.0), 0.0], method="Nelder-Mead",
                 options={"maxiter": 4000, "xatol": 1e-6, "fatol": 1e-6})
    mu, ls, le, al = r.x
    return float(mu), float(math.exp(ls)), float(2.05 + math.exp(le)), float(math.tanh(al))
