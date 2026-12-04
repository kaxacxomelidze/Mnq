import numpy as np
import pytest

from mnq.config import CostConfig
from mnq.instrument import MNQ
from mnq.quant.expected_value import bracket_economics, ev_breakdown, ev_from_samples, expected_value

COSTS = CostConfig(commission_per_side=0.62, half_spread_ticks=0.5, entry_slippage_ticks=0.5, stop_slippage_ticks=1)


def test_mnq_spec():
    assert MNQ.point_value == 2.0
    assert MNQ.round_to_tick(100.13) == 100.25
    assert MNQ.round_to_tick(100.12) == 100.0
    assert MNQ.ceil_to_tick(100.01) == 100.25
    assert MNQ.is_on_grid(100.75) and not MNQ.is_on_grid(100.1)
    assert MNQ.points_to_usd(10, 3) == 60.0


def test_economics_values():
    e = bracket_economics(20, 10, COSTS)
    assert e.win_usd == 40.0
    assert e.loss_usd == pytest.approx(20.5)          # 10 pts + 1 tick stop slippage
    assert e.fixed_cost_usd == pytest.approx(1.74)    # 2*0.62 + 1 tick entry
    assert e.net_win == pytest.approx(38.26)
    assert e.net_loss == pytest.approx(22.24)


def test_ev_zero_at_breakeven():
    e = bracket_economics(20, 10, COSTS)
    assert expected_value(e.breakeven_p, e) == pytest.approx(0.0, abs=1e-9)


def test_driftless_geometry_has_negative_ev():
    # p = sl/(tp+sl) is the driftless first-passage probability: gross EV 0, net EV = -costs
    for tp, sl in [(10, 10), (20, 10), (10, 20)]:
        e = bracket_economics(tp, sl, COSTS)
        assert expected_value(sl / (tp + sl), e) < 0


def test_invalid_inputs():
    with pytest.raises(ValueError):
        bracket_economics(0, 10, COSTS)
    e = bracket_economics(10, 10, COSTS)
    with pytest.raises(ValueError):
        expected_value(0.8, e, p_timeout=0.3)


def test_ev_from_samples_lower_bound_below_mean():
    x = np.random.default_rng(0).normal(1.0, 5.0, 400)
    est = ev_from_samples(x, 0.05)
    assert est.ev_lo < est.ev
    assert est.n == 400


def test_itemized_costs_sum_and_breakdown():
    c = CostConfig(commission_per_side=0.5, exchange_fee_per_side=0.2, half_spread_ticks=0.5,
                   entry_slippage_ticks=1, stop_slippage_ticks=1)
    e = bracket_economics(20, 10, c)
    assert e.fixed_cost_usd == pytest.approx(1.0 + 0.4 + 0.25 + 0.5)
    b = ev_breakdown(0.4, 0.1, e, timeout_pnl_usd=-2.0, ev_lo=-1.0, contracts=2)
    assert b["ev_per_contract_usd"] == pytest.approx(expected_value(0.4, e, 0.1, -2.0))
    assert b["ev_total_usd"] == pytest.approx(2 * b["ev_per_contract_usd"])
    assert b["p_loss"] == pytest.approx(0.5)
    for k in ("commission_usd", "exchange_fees_usd", "spread_cost_usd", "expected_slippage_usd", "ev_pct_of_risk"):
        assert k in b


def test_stop_slippage_scales_with_volatility():
    c = CostConfig(stop_slippage_ticks=1, stop_slippage_atr_frac=0.05)
    calm = bracket_economics(20, 10, c, atr_points=4)       # 0.05*4 = 0.2 < 1 tick
    fast = bracket_economics(20, 10, c, atr_points=40)      # 0.05*40 = 2 pts
    assert calm.stop_slippage_usd == pytest.approx(0.5)
    assert fast.stop_slippage_usd == pytest.approx(4.0)


def test_dependence_widens_bounds():
    from mnq.quant.stats import (block_bootstrap_mean_lower_bound, effective_sample_size,
                                 hac_mean_lower_bound, mean_lower_bound)
    rng = np.random.default_rng(1)
    e = rng.normal(0, 1, 3000)
    x = np.empty_like(e)
    x[0] = e[0]
    for t in range(1, e.size):
        x[t] = 0.5 * x[t - 1] + e[t]
    x += 0.2
    assert effective_sample_size(x) == pytest.approx(3000 / 3, rel=0.25)   # tau = (1+rho)/(1-rho) = 3
    iid = mean_lower_bound(x)
    assert hac_mean_lower_bound(x) < iid
    assert block_bootstrap_mean_lower_bound(x) < iid
    white = rng.normal(0, 1, 3000)
    assert effective_sample_size(white) > 2000
