import math
from datetime import datetime, timezone

import numpy as np
import pytest

from mnq.options import black76 as b76
from mnq.options.iron_condor import (OptionsConfig, build_condor, condor_stats, decide_condor, iv_percentile,
                                     iv_rank, simulate_managed)

F, K, T, S = 21000.0, 20500.0, 45 / 365, 0.22
FREE = OptionsConfig(commission_per_leg=0.0, slippage_points_per_leg=0.0, premium_tick=1e-9,
                     vol_stress=1.0, tail_df=1e6, max_loss_usd=10_000)


def test_put_call_parity():
    for r in (0.0, 0.05):
        c, p = b76.price(F, K, T, S, True, r), b76.price(F, K, T, S, False, r)
        assert c - p == pytest.approx(math.exp(-r * T) * (F - K), abs=1e-8)


def test_greeks_match_finite_differences():
    h = 1e-3
    assert b76.delta(F, K, T, S, True) == pytest.approx(
        (b76.price(F + h, K, T, S, True) - b76.price(F - h, K, T, S, True)) / (2 * h), rel=1e-5)
    assert b76.gamma(F, K, T, S) == pytest.approx(
        (b76.delta(F + 1, K, T, S, True) - b76.delta(F - 1, K, T, S, True)) / 2, rel=1e-4)
    assert b76.vega(F, K, T, S) == pytest.approx(
        (b76.price(F, K, T, S + 1e-5, False) - b76.price(F, K, T, S - 1e-5, False)) / 2e-5, rel=1e-5)
    dt = 1e-5
    assert b76.theta(F, K, T, S, False) == pytest.approx(
        -(b76.price(F, K, T + dt, S, False) - b76.price(F, K, T - dt, S, False)) / (2 * dt), rel=1e-4)


def test_vectorized_matches_scalar():
    Fs = np.array([20000.0, 21000.0, 22000.0])
    v = b76.price_vec(Fs, K, T, S, False)
    assert np.allclose(v, [b76.price(f, K, T, S, False) for f in Fs])


def test_implied_vol_roundtrip_and_bounds():
    for k in (19000.0, 21000.0, 23000.0):
        for call in (True, False):
            px = b76.price(F, k, T, S, call)
            assert b76.implied_vol(px, F, k, T, call) == pytest.approx(S, abs=1e-7)
    with pytest.raises(ValueError):
        b76.implied_vol(F + 1, F, K, T, True)


def test_strike_for_delta():
    for d in (0.16, 0.30):
        kp = b76.strike_for_delta(F, T, S, d, is_call=False)
        kc = b76.strike_for_delta(F, T, S, d, is_call=True)
        assert b76.delta(F, kp, T, S, False) == pytest.approx(-d, abs=1e-9)
        assert b76.delta(F, kc, T, S, True) == pytest.approx(d, abs=1e-9)
        assert kp < F < kc


def test_condor_structure_and_exact_risk():
    cfg = OptionsConfig()
    c = build_condor(F, 45, lambda k: S, 5, cfg)
    assert c.put_long < c.put_short < F < c.call_short < c.call_long
    assert c.put_short % cfg.strike_step == 0 and c.call_short % cfg.strike_step == 0
    assert c.put_width == c.call_width == 50
    assert c.payoff_points(np.array([F]))[0] == pytest.approx(c.credit_points)
    worst = c.payoff_points(np.array([1000.0, 50000.0]))
    assert np.allclose(worst, c.credit_points - 50)                 # loss capped at wing - credit
    assert c.max_loss_usd == pytest.approx((50 - c.credit_points) * 2 + c.entry_costs_usd + c.exit_costs_usd)
    lo, hi = c.breakevens
    assert c.payoff_points(np.array([lo, hi])) == pytest.approx([0, 0], abs=1e-9)


def test_no_edge_means_zero_ev():
    # IV == realized vol, lognormal, no costs => fair game: EV ~ 0 (held to expiry and managed)
    c = build_condor(F, 45, lambda k: S, 8, FREE)
    st = condor_stats(c, S, S, FREE)
    assert st.ev_expiry_lognormal_usd == pytest.approx(0, abs=0.05)
    m = simulate_managed(c, 45, lambda k: S, S, FREE, n_paths=20000, seed=3)
    se = abs(m.avg_loss_usd) * 3 / math.sqrt(20000) + 1.0
    assert abs(m.ev_usd) < se


def test_volatility_risk_premium_creates_ev():
    c = build_condor(F, 45, lambda k: 0.26, 8, FREE)
    assert condor_stats(c, 0.18, 0.26, FREE).ev_expiry_usd > 0
    assert condor_stats(c, 0.34, 0.26, FREE).ev_expiry_usd < 0


def test_iv_rank_percentile():
    h = np.linspace(0.10, 0.30, 100)
    assert iv_rank(0.20, h) == pytest.approx(50)
    assert iv_rank(0.40, h) == 100
    assert iv_percentile(0.20, h) == pytest.approx(50)
    with pytest.raises(ValueError):
        iv_rank(0.2, h[:5])


HIST = np.linspace(0.15, 0.35, 252)
NOW = datetime(2026, 1, 6, 16, 0, tzinfo=timezone.utc)      # Tue 11:00 ET


def risk(**kw):
    from mnq.config import RiskConfig
    from mnq.risk.manager import RiskManager
    from mnq.session import OPTIONS_SESSION
    return RiskManager(RiskConfig(**kw), OPTIONS_SESSION)


def test_decide_low_iv_rank_no_trade():
    d = decide_condor(F, 45, lambda k: 0.17, HIST, 0.12, risk(), NOW)
    assert d.action == "NO_TRADE" and "IV rank" in d.reasons[1]


def test_decide_no_vrp_no_trade():
    d = decide_condor(F, 45, lambda k: 0.26, HIST, 0.26, risk(), NOW, n_paths=1500)
    assert d.action == "NO_TRADE"


def test_decide_trades_only_within_max_loss():
    cfg = OptionsConfig(commission_per_leg=0.0, slippage_points_per_leg=0.0, max_loss_usd=100)
    d = decide_condor(F, 45, lambda k: 0.26, HIST, 0.16, risk(), NOW, cfg, n_paths=1500)
    assert d.action == "SELL_IRON_CONDOR"
    assert d.condor["max_loss_usd"] <= 100
    assert d.contracts * d.condor["max_loss_usd"] <= 100
    assert all(c["max_loss_usd"] <= 100 for c in d.candidates)


def test_config_validation():
    with pytest.raises(ValueError):
        OptionsConfig(exit_dte=50).validate()
    with pytest.raises(ValueError):
        OptionsConfig(tail_df=2).validate()


def test_options_go_through_risk_manager():
    cfg = OptionsConfig(commission_per_leg=0.0, slippage_points_per_leg=0.0, max_loss_usd=100)
    r = risk()
    r.engage_kill_switch("test")
    d = decide_condor(F, 45, lambda k: 0.26, HIST, 0.16, r, NOW, cfg, n_paths=800)
    assert d.action == "NO_TRADE" and "kill switch" in " ".join(d.reasons)
    r2 = risk(max_daily_loss=300)
    r2.record_closed_trade(-260, NOW)                         # $40 left today
    d2 = decide_condor(F, 45, lambda k: 0.26, HIST, 0.16, r2, NOW, cfg, n_paths=800)
    if d2.action == "SELL_IRON_CONDOR":
        assert d2.contracts * d2.condor["max_loss_usd"] <= 40 + 1e-9
    r3 = risk(max_options_loss_in_use=300)
    r3.update_position(0, 0, options_loss_in_use=290)
    d3 = decide_condor(F, 45, lambda k: 0.26, HIST, 0.16, r3, NOW, cfg, n_paths=800)
    assert d3.action == "NO_TRADE"


def test_sizing_maximizes_total_ev():
    cfg = OptionsConfig(commission_per_leg=0.0, slippage_points_per_leg=0.0, max_loss_usd=100)
    d = decide_condor(F, 45, lambda k: 0.26, HIST, 0.16, risk(), NOW, cfg, n_paths=1500)
    best_total = max(c["total_ev_lo_usd"] for c in d.candidates if c["ev_managed_lo_usd"] > 0)
    chosen = [c for c in d.candidates if c["max_loss_usd"] == d.condor["max_loss_usd"]][0]
    assert chosen["total_ev_lo_usd"] == pytest.approx(best_total)
