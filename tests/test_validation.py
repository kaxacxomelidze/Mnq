"""Step 3: calibration, purged walk-forward, regime validation."""
import numpy as np
import pytest

from mnq.config import RiskConfig, Settings, StatsConfig
from mnq.data.synthetic import synthetic_bars
from mnq.decision.engine import EngineParams
from mnq.features import FeatureParams
from mnq.quant.calibration import brier, calibration_report, ece, log_loss, reliability
from mnq.research.build import historical_features
from mnq.research.regime_validation import regime_validation
from mnq.research.walkforward import make_folds, walk_forward

FP = FeatureParams(vol_rank_window=120, regime_window=60, ewma_warmup=150)
PARAMS = EngineParams(features=FP, brackets=((1.0, 1.0), (2.0, 1.0)), condition_on_session=False)
SETTINGS = Settings(risk=RiskConfig(max_daily_loss=1000, max_risk_per_trade=200, max_drawdown=3000),
                    stats=StatsConfig(min_samples=100, forgetting=1.0))


def test_scores_basic():
    p, y = np.array([0.0, 1.0]), np.array([0.0, 1.0])
    assert brier(p, y) == 0 and log_loss(p, y) < 1e-9
    with pytest.raises(ValueError):
        brier([0.5, 1.2], [0, 1])


def test_calibrated_vs_overconfident():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.2, 0.8, 20000)
    y = (rng.uniform(size=p.size) < p).astype(float)
    good = calibration_report(p, y)
    assert good.ece < 0.02 and abs(good.slope - 1) < 0.1 and good.verdict() == "CALIBRATED"
    over = np.clip(0.5 + 2.0 * (p - 0.5), 0.01, 0.99)               # pushed to the extremes
    bad = calibration_report(over, y)
    assert bad.ece > 0.05 and bad.slope < 0.7 and bad.verdict() == "MISCALIBRATED"
    assert sum(b.n for b in reliability(p, y)) == p.size
    assert calibration_report(p[:50], y[:50]).verdict() == "INSUFFICIENT_DATA"
    assert ece(p, y) == pytest.approx(good.ece)


def test_folds_embargo_no_overlap():
    folds = make_folds(10000, 3000, 1000, embargo=50)
    assert len(folds) >= 5
    for f in folds:
        assert f.train_end + 50 == f.test_start and f.test_end - f.test_start == 1000
        assert f.train_end - f.train_start == 3000
    for a, b in zip(folds, folds[1:]):
        assert b.test_start >= a.test_end                       # test windows disjoint
    anch = make_folds(10000, 3000, 1000, 50, anchored=True)
    assert all(f.train_start == 0 for f in anch)
    with pytest.raises(ValueError):
        make_folds(100, 0, 10, 0)


def test_walk_forward_random_walk_is_calibrated_and_finds_no_edge():
    df = synthetic_bars(n=12000, drift_per_bar=0.0, seed=21)
    rep = walk_forward(df, SETTINGS, PARAMS, train_bars=6000, test_bars=2000)
    s = rep.summary()
    assert s["n_folds"] >= 2 and s["oos_events"] > 100
    assert rep.oos_trades == 0                                   # nothing evidenced on noise
    cal = rep.pooled_calibration
    assert cal is not None and cal.ece < 0.1                    # shrunk-to-prior p is near base rate
    for f in rep.folds:                                          # purge: no test label before test_start
        assert f.fold.test_start - f.fold.train_end == PARAMS.horizon


def test_regime_validation_separates_volatility():
    df = synthetic_bars(n=15000, seed=31)
    feats = historical_features(df, PARAMS)
    out = regime_validation(df, feats, horizon=30)
    assert out["n"] > 100 and len(out["regimes"]) >= 2
    for v in out["regimes"].values():
        lo, hi = v["fwd_rv_ci"]
        assert lo <= v["fwd_rv_mean"] <= hi
