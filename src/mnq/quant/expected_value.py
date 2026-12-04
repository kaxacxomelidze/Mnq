"""Expected value of a bracket trade, net of costs, with confidence bounds.

All amounts are USD per contract. See docs/MATH_SPEC.md §1-2.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from mnq.config import CostConfig
from mnq.instrument import MNQ, Instrument
from mnq.quant.stats import block_bootstrap_mean_lower_bound, effective_sample_size, hac_mean_lower_bound


@dataclass(frozen=True)
class BracketEconomics:
    """Dollar outcomes of one contract for a TP/SL bracket, with every cost itemized."""
    tp_points: float
    sl_points: float
    win_usd: float            # gross TP profit
    sl_gross_usd: float       # gross SL loss at the stop price (positive number)
    stop_slippage_usd: float  # expected extra loss when the stop fills
    commission_rt_usd: float
    fees_rt_usd: float
    spread_usd: float         # half-spread paid on the market entry
    entry_slippage_usd: float
    market_exit_usd: float    # spread + slippage paid again if closed at market (time-out)

    @property
    def loss_usd(self) -> float:
        return self.sl_gross_usd + self.stop_slippage_usd

    @property
    def fixed_cost_usd(self) -> float:
        return self.commission_rt_usd + self.fees_rt_usd + self.spread_usd + self.entry_slippage_usd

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

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(fixed_cost_usd=self.fixed_cost_usd, net_win=self.net_win, net_loss=self.net_loss,
                 breakeven_p=self.breakeven_p)
        return d


def bracket_economics(tp_points: float, sl_points: float, costs: CostConfig,
                      instrument: Instrument = MNQ, atr_points: float | None = None) -> BracketEconomics:
    if tp_points <= 0 or sl_points <= 0:
        raise ValueError("tp_points and sl_points must be positive")
    pv = instrument.point_value
    tick = instrument.tick_size
    stop_slip_pts = costs.stop_slippage_ticks * tick
    if atr_points is not None and costs.stop_slippage_atr_frac > 0:
        stop_slip_pts = max(stop_slip_pts, costs.stop_slippage_atr_frac * atr_points)
    spread = costs.half_spread_ticks * tick * pv
    slip = costs.entry_slippage_ticks * tick * pv
    return BracketEconomics(
        tp_points=tp_points, sl_points=sl_points,
        win_usd=tp_points * pv,
        sl_gross_usd=sl_points * pv,
        stop_slippage_usd=stop_slip_pts * pv,
        commission_rt_usd=2 * costs.commission_per_side,
        fees_rt_usd=2 * costs.exchange_fee_per_side,
        spread_usd=spread,
        entry_slippage_usd=slip,
        market_exit_usd=spread + slip,
    )


def expected_value(p_win: float, econ: BracketEconomics,
                   p_timeout: float = 0.0, timeout_pnl_usd: float = 0.0) -> float:
    """EV = p_tp*W - p_sl*L + p_to*E[R_to] - fixed costs (USD per contract).

    timeout_pnl_usd is the GROSS expected P/L of time-outs net of the market-exit cost but
    before the fixed (entry + commission) costs.
    """
    if not 0 <= p_win <= 1 or not 0 <= p_timeout <= 1 or p_win + p_timeout > 1 + 1e-12:
        raise ValueError("invalid probabilities")
    p_loss = 1.0 - p_win - p_timeout
    return (p_win * econ.win_usd - p_loss * econ.loss_usd
            + p_timeout * timeout_pnl_usd - econ.fixed_cost_usd)


def ev_breakdown(p_win: float, p_timeout: float, econ: BracketEconomics, timeout_pnl_usd: float,
                 ev_lo: float, contracts: int = 1) -> dict:
    """Line-item EV display required by the spec (Phase 4)."""
    p_loss = max(0.0, 1.0 - p_win - p_timeout)
    ev = expected_value(p_win, econ, p_timeout, timeout_pnl_usd)
    return {
        "p_win": p_win, "p_loss": p_loss, "p_timeout": p_timeout,
        "expected_gross_profit_usd": p_win * econ.win_usd + p_timeout * max(0.0, timeout_pnl_usd),
        "expected_gross_loss_usd": p_loss * econ.sl_gross_usd + p_timeout * max(0.0, -timeout_pnl_usd),
        "commission_usd": econ.commission_rt_usd,
        "exchange_fees_usd": econ.fees_rt_usd,
        "spread_cost_usd": econ.spread_usd,
        "expected_slippage_usd": econ.entry_slippage_usd + p_loss * econ.stop_slippage_usd,
        "ev_per_contract_usd": ev,
        "ev_lo_per_contract_usd": ev_lo,
        "ev_total_usd": ev * contracts,
        "risk_per_contract_usd": econ.net_loss,
        "ev_pct_of_risk": ev / econ.net_loss if econ.net_loss > 0 else 0.0,
        "contracts": contracts,
    }


@dataclass(frozen=True)
class EVEstimate:
    ev: float
    ev_lo: float
    method: str
    n: int
    n_eff: float

    def to_dict(self) -> dict:
        return asdict(self)


def ev_from_samples(net_pnl_usd: np.ndarray, alpha: float) -> EVEstimate:
    """Conservative EV from realized per-contract net outcomes, robust to serial dependence.

    min( Newey-West HAC t-bound , stationary block-bootstrap bound ). Outcomes cluster by
    regime/volatility, so i.i.d. bounds would be too narrow (audit F-03).
    """
    x = np.asarray(net_pnl_usd, dtype=float)
    if x.size < 5:
        return EVEstimate(ev=float(x.mean()) if x.size else 0.0, ev_lo=-math.inf, method="insufficient",
                          n=x.size, n_eff=float(x.size))
    lo = min(hac_mean_lower_bound(x, alpha), block_bootstrap_mean_lower_bound(x, alpha))
    return EVEstimate(ev=float(x.mean()), ev_lo=lo, method="min(HAC-t, block-bootstrap)", n=x.size,
                      n_eff=effective_sample_size(x))
