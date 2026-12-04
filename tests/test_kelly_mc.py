import numpy as np
import pytest

from mnq.quant.kelly import kelly_binary, kelly_empirical, size_position
from mnq.quant.monte_carlo import run_monte_carlo, stress_trades
from mnq.quant.stats import longest_losing_streak, max_drawdown, performance_report, wilson_interval


def test_kelly_binary():
    assert kelly_binary(0.6, 1, 1) == pytest.approx(0.2)
    assert kelly_binary(0.5, 1, 1) == pytest.approx(0.0)
    assert kelly_binary(0.4, 1, 1) < 0


def test_kelly_empirical_matches_binary():
    r = np.array([1.0] * 60 + [-1.0] * 40)
    assert kelly_empirical(r) == pytest.approx(0.2, abs=1e-3)
    assert kelly_empirical(np.array([-1.0, 0.5])) == 0.0


def test_sizing_caps():
    s = size_position(0.6, 20, 20, 10_000, 0.25, 100, 5, 300)
    # kelly: 0.25*0.2*10000/20 = 25; risk cap 100/20 = 5; max contracts 5
    assert s.contracts == 5
    s2 = size_position(0.6, 20, 20, 10_000, 0.25, 1000, 50, 30)
    assert s2.contracts == 1 and s2.limited_by == "remaining_daily_loss"
    s3 = size_position(0.45, 20, 20, 10_000, 0.25, 100, 5, 300)
    assert s3.contracts == 0
    with pytest.raises(ValueError):
        size_position(0.6, 20, 20, 10_000, 1.0, 100, 5, 300)


def test_stats():
    assert max_drawdown(np.array([10, -5, -10, 20, -3.0])) == 15
    assert longest_losing_streak(np.array([1, -1, -1, 2, -1, -1, -1.0])) == 3
    lo, hi = wilson_interval(50, 100)
    assert lo < 0.5 < hi
    rep = performance_report(np.array([10, -5, 10, -5, 10.0]))
    assert rep.win_rate == pytest.approx(0.6)
    assert rep.profit_factor == pytest.approx(3.0)
    assert rep.expectancy == pytest.approx(4.0)


def test_monte_carlo_positive_vs_negative_edge():
    good = np.array([20.0] * 220 + [-20.0] * 180)     # exactly 55% winners
    bad = np.array([20.0] * 180 + [-20.0] * 220)      # exactly 45% winners
    g = run_monte_carlo(good, n_trades=300, n_paths=2000, dd_threshold=1500)
    b = run_monte_carlo(bad, n_trades=300, n_paths=2000, dd_threshold=1500)
    assert g.final_pnl_p50 > 0 > b.final_pnl_p50
    assert g.risk_of_ruin <= b.risk_of_ruin
    assert g.max_dd_p95 >= g.max_dd_p50
    blk = run_monte_carlo(good, n_trades=300, n_paths=2000, method="block")
    assert blk.method == "block"


def test_monte_carlo_validation_and_stress():
    with pytest.raises(ValueError):
        run_monte_carlo(np.ones(5))
    x = np.array([10.0] * 50 + [-10.0] * 50)
    s = stress_trades(x, win_rate_drop=0.1, cost_increase_usd=1.0)
    assert s.mean() < x.mean()
