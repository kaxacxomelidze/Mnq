"""Step 5: skew, stochastic IV, HAR forecaster, quotes-only chain decisions, BAW, CM IV.

The option chains below are TEST FIXTURES built from Black-76 with explicit spreads; they are
not market data and are never used outside tests.
"""
import math
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from mnq.config import RiskConfig
from mnq.options import black76 as b76
from mnq.options.chain import (ContractSpec, LiquidityConfig, OptionChain, OptionQuote,
                               constant_maturity_atm_iv)
from mnq.options.iron_condor import (OptionsConfig, build_condor, condor_stats, decide_condor_from_chain,
                                     simulate_managed, terminal_grid)
from mnq.quant.distributions import fit_skewt, skewt_pdf, skewt_rvs
from mnq.quant.rv_forecast import evaluate_har, har_forecast
from mnq.risk.manager import RiskManager
from mnq.session import OPTIONS_SESSION

NOW = datetime(2026, 3, 2, 16, 0, tzinfo=timezone.utc)
SPEC = ContractSpec(version="test-fixture", verified=True)


# ---------------------------------------------------------------- distributions
def test_skewt_is_standardized_and_left_skewed():
    z = np.linspace(-40, 40, 200001)
    dz = z[1] - z[0]
    for lam in (0.0, -0.3):
        p = skewt_pdf(z, 5.0, lam)
        assert (p * dz).sum() == pytest.approx(1, abs=1e-4)
        assert (z * p * dz).sum() == pytest.approx(0, abs=1e-3)
        assert (z * z * p * dz).sum() == pytest.approx(1, abs=5e-3)
    p = skewt_pdf(z, 5.0, -0.3)
    assert (z ** 3 * p * dz).sum() < -0.3
    x = skewt_rvs(5.0, -0.3, 200000, np.random.default_rng(0))
    assert abs(x.mean()) < 0.01 and x.std() == pytest.approx(1, abs=0.02)


def test_fit_skewt_recovers_parameters():
    x = 0.001 * skewt_rvs(5.0, -0.3, 20000, np.random.default_rng(1))
    mu, s, eta, lam = fit_skewt(x)
    assert s == pytest.approx(0.001, rel=0.05) and lam == pytest.approx(-0.3, abs=0.07) and 3.5 < eta < 7.5


def test_negative_skew_raises_put_side_risk():
    cfg = OptionsConfig()
    c = build_condor(20000, 45, lambda k: 0.22, 3, cfg)
    FT, w = terminal_grid(c.F, c.T, 0.2, 4.0, skew=-0.3)
    p_put = w[FT <= c.put_short].sum()
    p_call = w[FT >= c.call_short].sum()
    assert p_put > p_call
    assert (FT * w).sum() == pytest.approx(c.F, rel=1e-9)          # still a martingale


def test_stochastic_iv_lowers_managed_ev():
    flat = OptionsConfig(iv_vol_daily=0.0, jump_prob_per_day=0.0, tail_skew=0.0)
    sto = OptionsConfig()
    iv = lambda k: 0.24
    c = build_condor(20000, 45, iv, 4, flat)
    m0 = simulate_managed(c, 45, iv, 0.17, flat, n_paths=3000, seed=3)
    m1 = simulate_managed(c, 45, iv, 0.17, sto, n_paths=3000, seed=3)
    assert m1.ev_usd < m0.ev_usd
    assert m1.p_iv_up_20pct > m0.p_iv_up_20pct == 0.0
    assert hasattr(m1, "mc_ci") and not hasattr(m1, "win_rate_ci")


# ---------------------------------------------------------------- HAR
def _garch_rv(n=900, seed=0):
    rng = np.random.default_rng(seed)
    v, out = 1e-4, []
    for _ in range(n):
        v = 1e-4 * 0.05 + 0.15 * v * rng.chisquare(1) + 0.8 * v
        out.append(v * rng.chisquare(20) / 20)
    return np.array(out)


def test_har_forecast_and_oos_evaluation():
    rv = _garch_rv()
    f = har_forecast(rv, horizon=24)
    assert 0 < f.sigma_annual < f.sigma_hi_annual and f.stress_factor > 1
    ev = evaluate_har(rv, horizon=10, min_train=300, step=10)
    assert ev["n"] > 20 and ev["qlike_har"] <= ev["qlike_naive"] * 1.05


# ---------------------------------------------------------------- BAW
def test_baw_american_bounds():
    for call in (True, False):
        for F in (80, 100, 120):
            e = b76.price(F, 100, 0.5, 0.25, call, 0.05)
            a = b76.american_price(F, 100, 0.5, 0.25, call, 0.05)
            assert a >= e - 1e-12 and a >= max(0, (F - 100) if call else (100 - F)) - 1e-12
            assert b76.american_price(F, 100, 0.5, 0.25, call, 0.0) == pytest.approx(
                b76.price(F, 100, 0.5, 0.25, call, 0.0))


# ---------------------------------------------------------------- chain fixtures
def make_chain(F=20000.0, ivs=((45, 0.26), (17, 0.22)), skew=0.0, oi=500, spread=1.0, ts=NOW,
               spec=SPEC, step=50.0) -> OptionChain:
    quotes = []
    for dte, atm in ivs:
        exp = (ts + timedelta(days=dte)).date()
        T = (datetime.combine(exp, spec.expiry_time_et, OptionChain.__init__.__globals__["ET"])
             .astimezone(timezone.utc) - ts).total_seconds() / (365 * 86400)
        for k in np.arange(F - 4000, F + 4000 + 1, step):
            vol = atm + skew * (F - k) / F
            for call in (True, False):
                m = b76.price(F, k, T, vol, call)
                bid = max(0.0, math.floor((m - spread / 2) * 4) / 4)
                ask = math.ceil((m + spread / 2) * 4) / 4
                quotes.append(OptionQuote(exp, float(k), call, bid, ask, oi, 10, ts))
    return OptionChain(F, ts, quotes, spec, source="TEST-FIXTURE")


def test_constant_maturity_interpolates_total_variance():
    ch = make_chain()
    e1, e2 = ch.expiries()
    v1, v2 = ch.atm_iv(e1, NOW), ch.atm_iv(e2, NOW)
    T1, T2 = ch.T(e1, NOW), ch.T(e2, NOW)
    cm = constant_maturity_atm_iv(ch, NOW, 30)
    Tt = 30 / 365
    w = v1 ** 2 * T1 + (v2 ** 2 * T2 - v1 ** 2 * T1) * (Tt - T1) / (T2 - T1)
    assert cm == pytest.approx(math.sqrt(w / Tt), rel=1e-9)
    assert min(v1, v2) <= cm <= max(v1, v2)


def risk():
    return RiskManager(RiskConfig(max_risk_per_trade=500, max_daily_loss=1000,
                                  max_options_loss_in_use=1000), OPTIONS_SESSION)


HIST = np.linspace(0.12, 0.30, 252)       # constant-maturity IV history fixture


def test_chain_gates():
    ch = make_chain()
    cfg = OptionsConfig(max_loss_usd=500)
    d = decide_condor_from_chain(make_chain(spec=ContractSpec()), NOW, HIST, 0.15, risk(), cfg)
    assert d.action == "NO_TRADE" and "not verified" in d.reasons[0]
    d = decide_condor_from_chain(ch, NOW + timedelta(minutes=5), HIST, 0.15, risk(), cfg)
    assert "stale" in d.reasons[0]
    d = decide_condor_from_chain(make_chain(oi=0), NOW, HIST, 0.15, risk(), cfg)
    assert d.action == "NO_TRADE" and "OI 0" in d.reasons[0]
    d = decide_condor_from_chain(make_chain(spread=8.0), NOW, HIST, 0.15, risk(), cfg)
    assert d.action == "NO_TRADE" and "spread" in d.reasons[0]


def test_chain_credit_is_natural_and_decision_is_quote_priced():
    ch = make_chain()
    cfg = OptionsConfig(max_loss_usd=500, commission_per_leg=0.5)
    d = decide_condor_from_chain(ch, NOW, HIST, 0.12, risk(), cfg, n_paths=1500)
    assert d.pricing == "quotes"
    assert d.candidates, d.reasons
    if d.condor:
        c = d.condor
        e = (NOW + timedelta(days=45)).date()
        q = lambda k, call: ch.get(e, k, call)
        natural = (q(c["put_short"], False).bid + q(c["call_short"], True).bid
                   - q(c["put_long"], False).ask - q(c["call_long"], True).ask)
        assert c["credit_points"] == pytest.approx(math.floor(natural * 4 + 1e-9) / 4)
        assert c["max_loss_usd"] <= 500
    if d.action == "SELL_IRON_CONDOR":
        assert d.executable and d.managed["model_band"] is not None
    # no VRP => no trade
    d0 = decide_condor_from_chain(ch, NOW, HIST, 0.27, risk(), cfg, n_paths=1500)
    assert d0.action == "NO_TRADE"
