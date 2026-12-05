"""Step 4: data validation and event-driven futures backtest."""
from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from mnq.backtest.futures import FuturesBacktester, SimConfig, cost_sensitivity
from mnq.config import RiskConfig, Settings, StatsConfig
from mnq.data.loader import back_adjust, load_bars, normalize, validate
from mnq.data.synthetic import synthetic_bars
from mnq.decision.engine import EngineParams
from mnq.features import FeatureParams
from mnq.quant.monte_carlo import run_account_mc, stress_grid
from mnq.research.build import build_edge_store

FP = FeatureParams(vol_rank_window=120, regime_window=60, ewma_warmup=150)
PARAMS = EngineParams(features=FP, brackets=((1.0, 1.0), (2.0, 1.0)), condition_on_session=False)
SETTINGS = Settings(risk=RiskConfig(max_daily_loss=1000, max_risk_per_trade=200, max_drawdown=3000,
                                    max_consecutive_losses=50),
                    stats=StatsConfig(min_samples=100, forgetting=1.0))


# ---------------------------------------------------------------- data layer
def test_validate_flags_problems(tmp_path):
    df = synthetic_bars(n=600, seed=1)
    bad = df.copy()
    bad.iloc[10, bad.columns.get_loc("high")] = bad.iloc[10]["low"] - 1        # inconsistent OHLC
    bad.iloc[20, bad.columns.get_loc("close")] += 0.1                        # off tick grid
    bad = pd.concat([bad, bad.iloc[[30]]])                                   # duplicate
    bad = bad.drop(bad.index[100:140])                                       # gap in open market
    path = tmp_path / "bars.csv"
    bad.reset_index().to_csv(path, index=False)
    clean, rep = load_bars(path)
    assert rep.duplicates == 1 and rep.was_unsorted and rep.invalid_ohlc == 1 and rep.off_grid == 1
    assert rep.missing_open_bars == 42 and len(rep.gaps) == 3     # dropped invalid rows become gaps
    assert len(clean) == len(df) - 40 - 2
    assert not rep.quality_ok                                               # 40/600 missing > 0.5 %
    assert clean.index.tz is not None and clean.index.is_monotonic_increasing


def test_close_timestamp_convention_shifts_to_open():
    df = synthetic_bars(n=5, seed=1)
    raw = df.reset_index()
    raw["ts"] = raw["ts"] + timedelta(minutes=1)
    out = normalize(raw, timestamp="close")
    assert (out.index == df.index).all()


def test_stale_run_detected():
    df = synthetic_bars(n=200, seed=2)
    px = df["close"].iloc[50]
    for k in ("open", "high", "low", "close"):
        df.iloc[50:100, df.columns.get_loc(k)] = px
    _, rep = validate(df, check_gaps=False)
    assert rep.stale_runs and not rep.quality_ok


def test_back_adjust_panama():
    a = synthetic_bars(n=100, seed=3)
    b = a.copy()
    for k in ("open", "high", "low", "close"):
        b[k] = a[k] + 50.0                                                  # next contract trades +50
    roll = a.index[60]
    out = back_adjust([("MNQH6", a), ("MNQM6", b)], [roll])
    assert len(out) == 100 and out.index.is_monotonic_increasing
    assert np.allclose(out["close"].to_numpy(), b["close"].to_numpy())       # old contract shifted by +50
    with pytest.raises(ValueError):
        back_adjust([("A", a.iloc[:10]), ("B", b.iloc[50:])], [a.index[9]])


# ---------------------------------------------------------------- backtester
def test_random_walk_backtest_takes_no_trades():
    df = synthetic_bars(n=9000, drift_per_bar=0.0, seed=11)
    store = build_edge_store(df.iloc[:7000], SETTINGS, PARAMS)
    res = FuturesBacktester(SETTINGS, store, PARAMS).run(df, start=7000)
    assert res.metrics["n_trades"] == 0 and res.decisions > 1000
    assert res.metrics["no_trade_reasons"]                                  # every no-trade is explained


def test_drift_backtest_trades_long_with_consistent_accounting():
    df = synthetic_bars(n=9000, drift_per_bar=0.00025, sigma_per_bar=0.0006, seed=12)
    store = build_edge_store(df.iloc[:7000], SETTINGS, PARAMS)
    bt = FuturesBacktester(SETTINGS, store, PARAMS, SimConfig(latency_bars=0, seed=1))
    res = bt.run(df, start=7000)
    tf = res.trade_frame()
    assert len(tf) > 5 and (tf.direction == 1).all()
    assert (tf.costs_usd > 0).all() and (tf.gross_usd - tf.net_usd > 0).all()   # every trade pays costs
    # P/L reported to the risk manager equals the sum of net trade P/L
    assert bt.risk.state.total_realized == pytest.approx(tf.net_usd.sum())
    assert res.equity.iloc[-1] == pytest.approx(SETTINGS.risk.account_equity + tf.net_usd.sum())
    # bracket exits respect the price levels
    for t in res.trades:
        if t.exit_reason == "target":
            assert t.exit_price - t.entry_price == pytest.approx(t.tp_points * t.direction)
        if t.exit_reason == "stop":
            assert (t.entry_price - t.exit_price) * t.direction >= t.sl_points
        assert t.bars_held <= PARAMS.horizon
    for k in ("performance", "by_regime", "by_month", "cost_share_of_gross", "calmar", "dd_duration_days"):
        assert k in res.metrics
    # entry fills strictly after the decision bar
    entry = pd.Timestamp(res.trades[0].entry_ts)
    assert entry > df.index[7000 - 1]


def test_rejects_and_latency():
    df = synthetic_bars(n=9000, drift_per_bar=0.00025, sigma_per_bar=0.0006, seed=12)
    store = build_edge_store(df.iloc[:7000], SETTINGS, PARAMS)
    all_rej = FuturesBacktester(SETTINGS, store, PARAMS, SimConfig(reject_prob=1.0)).run(df, start=7000)
    assert all_rej.metrics["n_trades"] == 0 and all_rej.rejects > 0
    sens = cost_sensitivity(df, SETTINGS, store, PARAMS, multipliers=(1.0, 3.0), start=7000)
    assert sens["x3"]["n_trades"] <= sens["x1"]["n_trades"]


# ---------------------------------------------------------------- Monte Carlo
def test_account_mc_rules():
    rng = np.random.default_rng(0)
    good = rng.normal(80, 150, 250)
    r = run_account_mc(good, n_days=60, max_drawdown=1500, max_daily_loss=300, profit_target=3000)
    assert 0 <= r.prob_dd_breach < 0.2 and r.prob_target_before_breach > 0.5
    bad = rng.normal(-50, 300, 250)
    rb = run_account_mc(bad, n_days=60, drawdown_mode="eod_trailing")
    assert rb.prob_dd_breach > r.prob_dd_breach and rb.prob_daily_loss_breach > r.prob_daily_loss_breach
    grid = stress_grid(rng.normal(5, 40, 300), n_trades=200, n_paths=500)
    assert len(grid) == 9 and grid[-1]["expectancy"] < grid[0]["expectancy"]
