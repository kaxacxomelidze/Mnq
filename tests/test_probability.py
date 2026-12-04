import math

import numpy as np
import pytest

from mnq.quant.probability import (prob_adverse_excursion, prob_max_exceeds, prob_stay_in_range,
                                   prob_tp_before_sl, prob_up, shrink_drift)


def simulate_paths(mu, sigma, T, n_paths=20000, n_steps=2000, seed=0):
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    inc = rng.standard_normal((n_paths, n_steps)) * sigma * math.sqrt(dt) + mu * dt
    return np.cumsum(inc, axis=1)


def test_driftless_tp_sl():
    assert prob_tp_before_sl(10, 10, 0, 1) == pytest.approx(0.5)
    assert prob_tp_before_sl(20, 10, 0, 1) == pytest.approx(1 / 3)


def test_drift_monotone_and_limits():
    p0 = prob_tp_before_sl(10, 10, 0.0, 1.0)
    assert prob_tp_before_sl(10, 10, 0.05, 1.0) > p0 > prob_tp_before_sl(10, 10, -0.05, 1.0)
    assert prob_tp_before_sl(10, 10, 1e6, 1.0) == pytest.approx(1.0)
    assert prob_tp_before_sl(10, 10, -1e6, 1.0) == pytest.approx(0.0, abs=1e-12)
    assert 0 <= prob_tp_before_sl(10, 10, 50.0, 1.0) <= 1


def test_tp_sl_matches_simulation():
    mu, sigma, a, b = 0.3, 1.0, 1.0, 1.0
    paths = simulate_paths(mu, sigma, T=30.0, n_paths=4000, n_steps=6000, seed=1)
    hit_a = np.argmax(paths >= a, axis=1)
    hit_b = np.argmax(paths <= -b, axis=1)
    hit_a = np.where((paths >= a).any(axis=1), hit_a, 10**9)
    hit_b = np.where((paths <= -b).any(axis=1), hit_b, 10**9)
    emp = (hit_a < hit_b).mean()
    assert emp == pytest.approx(prob_tp_before_sl(a, b, mu, sigma), abs=0.03)


def test_prob_up():
    assert prob_up(0, 1, 5) == pytest.approx(0.5)
    assert prob_up(1, 1, 1) == pytest.approx(0.8413, abs=1e-4)


def test_max_and_adverse_vs_simulation():
    mu, sigma, T = 0.2, 1.0, 1.0
    paths = simulate_paths(mu, sigma, T)
    assert (paths.max(axis=1) >= 1.0).mean() == pytest.approx(prob_max_exceeds(1.0, mu, sigma, T), abs=0.02)
    assert (paths.min(axis=1) <= -1.0).mean() == pytest.approx(prob_adverse_excursion(1.0, mu, sigma, T), abs=0.02)
    # driftless closed form 2*Phi(-d/sqrt(T))
    assert prob_adverse_excursion(1.0, 0, 1, 1) == pytest.approx(0.3173, abs=1e-3)


def test_stay_in_range_vs_simulation():
    paths = simulate_paths(0.0, 1.0, 1.0)
    emp = (np.abs(paths).max(axis=1) < 1.5).mean()
    assert emp == pytest.approx(prob_stay_in_range(1.5, 1.0, 1.0), abs=0.02)
    assert prob_stay_in_range(100, 1, 1e-6) == pytest.approx(1.0)


def test_shrink_drift():
    assert shrink_drift(0.1, 0.8) == 0.0
    assert shrink_drift(0.1, 2.0) == pytest.approx(0.075)


def test_invalid():
    with pytest.raises(ValueError):
        prob_tp_before_sl(10, 10, 0, 0)
