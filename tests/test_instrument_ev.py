import numpy as np
import pytest

from mnq.config import CostConfig
from mnq.instrument import MNQ
from mnq.quant.expected_value import bracket_economics, ev_from_samples, expected_value

COSTS = CostConfig(commission_per_side=0.62, entry_slippage_ticks=1, stop_slippage_ticks=1)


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
