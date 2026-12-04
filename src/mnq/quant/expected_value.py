"""Expected value of a bracket trade, net of costs, with confidence bounds.

All amounts are USD per contract. See docs/MATH_SPEC.md §1-2.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from mnq.config import CostConfig
from mnq.instrument import MNQ, Instrument
from mnq.quant.stats import bootstrap_mean_lower_bound, mean_lower_bound


@dataclass(frozen=True)
class BracketEconomics:
    """Dollar outcomes of one contract for a TP/SL bracket."""
    tp_points: float
    sl_points: float
    win_usd: float            # gross TP profit
    loss_usd: float           # gross SL loss incl. stop slippage (positive number)
    fixed_cost_usd: float     # commissions both sides + entry slippage

    @property
    def net_win(self) -> float:
        return self.win_usd - self.fixed_cost_usd

    @property
    def net_loss(self) -> float:
        return self.loss_usd + self.fixed_cost_usd

    @property
    def breakeven_p(self) -> float:
        """Win probability at which EV = 0 (time-outs ignored)."""
        return self.net_loss / (self.net_win + self.net_loss)


def bracket_economics(tp_points: float, sl_points: float, costs: CostConfig,
                      instrument: Instrument = MNQ) -> BracketEconomics:
    if tp_points <= 0 or sl_points <= 0:
        raise ValueError("tp_points and sl_points must be positive")
    pv = instrument.point_value
    entry_slip = instrument.ticks_to_points(costs.entry_slippage_ticks)
    stop_slip = instrument.ticks_to_points(costs.stop_slippage_ticks)
    return BracketEconomics(
        tp_points=tp_points,
        sl_points=sl_points,
        win_usd=tp_points * pv,
        loss_usd=(sl_points + stop_slip) * pv,
        fixed_cost_usd=2 * costs.commission_per_side + entry_slip * pv,
    )


def expected_value(p_win: float, econ: BracketEconomics,
                   p_timeout: float = 0.0, timeout_pnl_usd: float = 0.0) -> float:
    """EV = p_tp*W - p_sl*L + p_to*E[R_to] - fixed costs (USD per contract)."""
    if not 0 <= p_win <= 1 or not 0 <= p_timeout <= 1 or p_win + p_timeout > 1 + 1e-12:
        raise ValueError("invalid probabilities")
    p_loss = 1.0 - p_win - p_timeout
    return (p_win * econ.win_usd - p_loss * econ.loss_usd
            + p_timeout * timeout_pnl_usd - econ.fixed_cost_usd)


@dataclass(frozen=True)
class EVEstimate:
    ev: float
    ev_lo: float
    method: str
    n: int

    def to_dict(self) -> dict:
        return asdict(self)


def ev_from_samples(net_pnl_usd: np.ndarray, alpha: float) -> EVEstimate:
    """Conservative EV from realized per-contract net outcomes.

    Uses the min of the t-bound and the bootstrap bound (the bootstrap covers skewed
    bracket payoffs; the t-bound covers small-sample bootstrap optimism).
    """
    x = np.asarray(net_pnl_usd, dtype=float)
    if x.size < 2:
        return EVEstimate(ev=float(x.mean()) if x.size else 0.0, ev_lo=-math.inf, method="insufficient", n=x.size)
    lo_t = mean_lower_bound(x, alpha)
    lo_b = bootstrap_mean_lower_bound(x, alpha)
    return EVEstimate(ev=float(x.mean()), ev_lo=min(lo_t, lo_b), method="min(t,bootstrap)", n=x.size)
