import pytest

from mnq.quant.bayes import BetaPosterior


def test_prior():
    b = BetaPosterior(0.4, prior_strength=20)
    assert b.mean == pytest.approx(0.4)
    assert b.n_eff == 0


def test_single_observation_cannot_dominate():
    b = BetaPosterior(0.5, prior_strength=20)
    b.update(True)
    assert b.mean - 0.5 < 1 / 21 + 1e-12


def test_converges_to_true_rate():
    b = BetaPosterior(0.5, prior_strength=20)
    b.update_many(600, 400)
    assert b.mean == pytest.approx(0.6, abs=0.01)
    lo, hi = b.interval(0.05)
    assert lo < 0.6 < hi
    assert b.lower(0.05) < b.mean < b.upper(0.05)


def test_forgetting_bounds_effective_sample():
    b = BetaPosterior(0.5, prior_strength=20, forgetting=0.99)
    for _ in range(5000):
        b.update(True)
    # stationary total = n0 + 1/(1-lambda) = 120
    assert b.alpha + b.beta == pytest.approx(120, rel=1e-3)


def test_validation():
    with pytest.raises(ValueError):
        BetaPosterior(1.0)
    with pytest.raises(ValueError):
        BetaPosterior(0.5, forgetting=0)
    with pytest.raises(ValueError):
        BetaPosterior(0.5).update(2)
