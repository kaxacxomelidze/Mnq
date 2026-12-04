"""Kelly criterion and conservative contract sizing. See docs/MATH_SPEC.md §8."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy.optimize import minimize_scalar

MAX_KELLY_FRACTION = 0.5


def kelly_binary(p: float, net_win: float, net_loss: float) -> float:
    """Optimal fraction of equity to RISK on a binary bet. <= 0 means do not bet."""
    if not 0 <= p <= 1:
        raise ValueError("p must be in [0,1]")
    if net_win <= 0 or net_loss <= 0:
        return 0.0 if net_win <= 0 else 1.0
    b = net_win / net_loss
    return p - (1 - p) / b


def kelly_empirical(outcomes_r: np.ndarray, f_max: float = 0.99) -> float:
    """argmax_f mean(log(1 + f*R)) where R = outcome / |max loss| (so R >= -1)."""
    r = np.asarray(outcomes_r, dtype=float)
    if r.size == 0 or r.mean() <= 0:
        return 0.0
    if r.min() >= 0:
        return f_max
    upper = min(f_max, 0.999 / -r.min())
    res = minimize_scalar(lambda f: -np.mean(np.log1p(f * r)), bounds=(0.0, upper), method="bounded")
    return float(max(0.0, res.x))


@dataclass(frozen=True)
class SizingResult:
    contracts: int
    kelly_full: float
    kelly_applied: float
    risk_per_contract: float
    limited_by: str

    def to_dict(self) -> dict:
        return asdict(self)


def size_position(p_lo: float, net_win: float, net_loss: float, equity: float,
                  kelly_fraction: float, max_risk_usd: float, max_contracts: int,
                  remaining_daily_usd: float) -> SizingResult:
    """Contracts = min(kelly, fixed-$ risk cap, max contracts, remaining daily allowance).

    `net_loss` is the full $ loss per contract if the stop is hit (incl. costs).
    `p_lo` must be a LOWER confidence bound on the win probability.
    """
    if not 0 < kelly_fraction <= MAX_KELLY_FRACTION:
        raise ValueError(f"kelly_fraction must be in (0, {MAX_KELLY_FRACTION}]")
    if net_loss <= 0:
        raise ValueError("net_loss must be > 0")
    f_star = kelly_binary(p_lo, net_win, net_loss)
    if f_star <= 0 or equity <= 0:
        return SizingResult(0, f_star, 0.0, net_loss, "no_edge_at_lower_bound")
    f = kelly_fraction * f_star
    caps = {
        "kelly": math.floor(f * equity / net_loss),
        "max_risk_per_trade": math.floor(max_risk_usd / net_loss),
        "max_contracts": max_contracts,
        "remaining_daily_loss": math.floor(max(0.0, remaining_daily_usd) / net_loss),
    }
    limited_by = min(caps, key=caps.get)
    return SizingResult(max(0, caps[limited_by]), f_star, f, net_loss, limited_by)
