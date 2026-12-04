import math

import numpy as np
import pytest

from mnq.quant.regime import (Regime, classify_regime, efficiency_ratio, newey_west_mean_tstat,
                              variance_ratio)
from mnq.quant.volatility import (VolBucket, atr, classify_vol, ewma_vol, ewma_vol_now, fit_garch11,
                                  realized_vol, rolling_vol, trailing_percentile, true_range)


def test_true_range_and_atr():
    h = np.array([10, 12, 11, 13.0])
    l = np.array([9, 10, 9, 11.0])
    c = np.array([9.5, 11, 10, 12.0])
    tr = true_range(h, l, c)
    assert tr.tolist() == [1.0, 2.5, 2.0, 3.0]
    a = atr(h, l, c, n=2)
    assert math.isnan(a[0]) and a[1] == pytest.approx(1.75)
    assert a[2] == pytest.approx(1.75 + (2.0 - 1.75) / 2)


def test_vol_estimators_recover_sigma():
    r = np.random.default_rng(0).normal(0, 0.01, 5000)
    assert np.nanmean(rolling_vol(r, 100)) == pytest.approx(0.01, rel=0.05)
    assert realized_vol(r, 100)[-1] == pytest.approx(0.1, rel=0.25)
    assert np.nanmean(ewma_vol(r)) == pytest.approx(0.01, rel=0.05)


def test_ewma_no_lookahead():
    r = np.random.default_rng(1).normal(0, 0.01, 200)
    base = ewma_vol(r)
    r2 = r.copy()
    r2[150] = 1.0                     # shock at t=150
    shocked = ewma_vol(r2)
    assert np.allclose(base[:151], shocked[:151], equal_nan=True)   # forecast for 150 unaffected
    now = ewma_vol_now(r2)
    assert now[150] > ewma_vol_now(r)[150]                          # nowcast includes r[150]


def test_garch_recovers_parameters():
    rng = np.random.default_rng(3)
    omega, a, b, n = 1e-6, 0.08, 0.90, 6000
    v, r = omega / (1 - a - b), np.empty(n)
    for t in range(n):
        r[t] = rng.standard_normal() * math.sqrt(v)
        v = omega + a * r[t] ** 2 + b * v
    fit = fit_garch11(r)
    assert fit.alpha == pytest.approx(a, abs=0.04)
    assert fit.beta == pytest.approx(b, abs=0.05)
    assert fit.persistence < 1
    assert fit.forecast_var(r[-1], v, 5).shape == (5,)


def test_garch_needs_data():
    with pytest.raises(ValueError):
        fit_garch11(np.zeros(50))


def test_percentile_and_buckets():
    x = np.arange(100, dtype=float)
    p = trailing_percentile(x, 20)
    assert p[-1] == pytest.approx(1.0)
    assert classify_vol(0.98) is VolBucket.EXTREME
    assert classify_vol(0.85) is VolBucket.HIGH
    assert classify_vol(0.1) is VolBucket.LOW
    assert classify_vol(0.5) is VolBucket.NORMAL
    assert classify_vol(float("nan")) is VolBucket.UNKNOWN


def test_variance_ratio_random_walk_vs_autocorrelated():
    rng = np.random.default_rng(5)
    e = rng.standard_normal(4000)
    vr, z = variance_ratio(e, 5)
    assert abs(z) < 3
    ar = np.empty_like(e)
    ar[0] = e[0]
    for t in range(1, e.size):
        ar[t] = 0.3 * ar[t - 1] + e[t]
    vr2, z2 = variance_ratio(ar, 5)
    assert vr2 > 1.2 and z2 > 1.96
    mr = np.diff(e)                         # strongly negatively autocorrelated
    assert variance_ratio(mr, 5)[1] < -1.96


def test_efficiency_ratio():
    assert efficiency_ratio(np.arange(10.0)) == pytest.approx(1.0)
    assert efficiency_ratio(np.array([1, 2, 1, 2, 1.0])) == 0.0


def test_nw_tstat_random_walk_false_positive_rate():
    rng = np.random.default_rng(7)
    hits = sum(abs(newey_west_mean_tstat(rng.standard_normal(120))) > 2.5 for _ in range(500))
    assert hits / 500 < 0.04


def test_classify_regime():
    rng = np.random.default_rng(9)
    trend = 20000 * np.exp(np.cumsum(0.002 + rng.normal(0, 0.0005, 121)))
    st = classify_regime(trend, VolBucket.NORMAL)
    assert st.regime in (Regime.TRENDING_UP, Regime.UNKNOWN) and st.data_ok
    assert classify_regime(trend, VolBucket.EXTREME).regime is Regime.UNSTABLE
    assert classify_regime(trend, VolBucket.NORMAL, stale=True).regime is Regime.UNSTABLE
    assert classify_regime(trend[:5], VolBucket.NORMAL).regime is Regime.UNKNOWN


def test_regime_states_and_change_point():
    rng = np.random.default_rng(21)
    # mean reverting: strongly negatively autocorrelated returns
    e = rng.normal(0, 0.0005, 401)
    mr = 20000 * np.exp(np.cumsum(np.diff(e)))
    assert classify_regime(mr, VolBucket.NORMAL).regime is Regime.MEAN_REVERTING
    # variance break: calm then a sudden 5x vol burst in the last 20 returns
    r = np.concatenate([rng.normal(0, 0.0003, 200), rng.normal(0, 0.0015, 20)])
    brk = 20000 * np.exp(np.cumsum(r))
    st = classify_regime(brk, VolBucket.NORMAL)
    assert st.regime is Regime.UNSTABLE and st.variance_break_p < 0.001
    # pure noise, normal vol: no forced label
    noise = 20000 * np.exp(np.cumsum(rng.normal(0, 0.0005, 121)))
    assert classify_regime(noise, VolBucket.NORMAL).regime in (Regime.UNKNOWN, Regime.RANGE_BOUND)
    assert classify_regime(noise, VolBucket.HIGH).regime in (Regime.HIGH_VOLATILITY, Regime.RANGE_BOUND)
    assert classify_regime(noise, VolBucket.UNKNOWN).data_ok is False


def test_variance_break_false_positive_rate():
    from mnq.quant.regime import variance_break_pvalue
    rng = np.random.default_rng(3)
    hits = sum(variance_break_pvalue(rng.normal(0, 1, 120)) < 0.001 for _ in range(1000))
    assert hits <= 5
