"""End-to-end checks of labeling -> edge store -> decision engine on SYNTHETIC data.

Negative control: a driftless random walk has no edge; the engine must not trade.
Positive control: a market with an injected drift; the engine must find the long edge.
"""
from datetime import timezone

import numpy as np
import pytest

from mnq.config import CostConfig, RiskConfig, Settings, StatsConfig
from mnq.data.synthetic import synthetic_bars
from mnq.decision.engine import Action, Bars, DecisionEngine, EngineParams
from mnq.research.build import build_edge_store
from mnq.research.edge_store import EdgeStore, SetupKey
from mnq.research.labeling import triple_barrier
from mnq.risk.manager import RiskManager

PARAMS = EngineParams(vol_rank_window=120, regime_window=60, brackets=((1.0, 1.0), (2.0, 1.0)))
SETTINGS = Settings(risk=RiskConfig(max_daily_loss=1000, max_risk_per_trade=200, max_drawdown=3000),
                    stats=StatsConfig(min_samples=100, forgetting=1.0))


def run_engine(df, store, start):
    eng = DecisionEngine(SETTINGS, store, RiskManager(SETTINGS.risk), PARAMS)
    out = []
    for i in range(start, len(df), 7):
        w = df.iloc[max(0, i - PARAMS.min_bars - 5):i + 1]
        ts = w.index[-1].to_pydatetime().astimezone(timezone.utc)
        out.append(eng.decide(Bars(ts, w.open.values, w.high.values, w.low.values, w.close.values)))
    return out


def test_triple_barrier_basic():
    o = np.array([100, 100, 100, 100, 100.0])
    h = np.array([100, 100, 103, 100, 100.0])
    l = np.array([100, 100, 99.5, 100, 100.0])
    c = np.array([100, 100, 101, 100, 100.0])
    a = np.full(5, 2.0)
    lab = triple_barrier(o, h, l, c, a, 1, 1.0, 1.0, horizon=2)
    assert lab.label[0] == 1 and lab.exit_points[0] == 2.0     # entry 100, TP 102 hit in bar 2
    lab = triple_barrier(o, h, l, c, a, -1, 1.0, 1.0, horizon=2)
    assert lab.label[0] == -1                                  # short: high 103 >= SL 102
    both = triple_barrier(o, h, np.array([100, 100, 97, 100, 100.0]), c, a, 1, 1.0, 1.0, 2)
    assert both.label[0] == -1                                 # same-bar ambiguity -> loss
    assert np.isnan(lab.label[-1]) and np.isnan(lab.label[-2]) # incomplete future: unlabeled


def test_unknown_setup_is_never_traded():
    store = EdgeStore(SETTINGS.stats, SETTINGS.costs)
    est = store.estimate(SetupKey(1, "NEUTRAL", "NORMAL", 1.0, 1.0), 20, 20)
    assert est.n == 0 and est.ev_usd < 0


def test_negative_control_random_walk_no_trades():
    df = synthetic_bars(n=9000, drift_per_bar=0.0, seed=11)
    store = build_edge_store(df.iloc[:7000], SETTINGS, PARAMS)
    decisions = run_engine(df, store, 7000)
    assert len(decisions) > 200
    trades = [d for d in decisions if d.action in (Action.LONG, Action.SHORT)]
    assert len(trades) == 0, [d.reasons for d in trades[:3]]
    assert all(d.reasons for d in decisions)                    # every decision is explained


def test_positive_control_detects_injected_edge():
    df = synthetic_bars(n=9000, drift_per_bar=0.00025, sigma_per_bar=0.0006, seed=12)
    store = build_edge_store(df.iloc[:7000], SETTINGS, PARAMS)
    decisions = run_engine(df, store, 7000)
    longs = [d for d in decisions if d.action is Action.LONG]
    shorts = [d for d in decisions if d.action is Action.SHORT]
    assert len(longs) > 0 and len(shorts) == 0
    d = longs[0]
    assert d.ev_lo_usd > 0 and d.contracts >= 1 and d.sl_points > 0
    assert "risk_verdict" in d.metrics and "sizing" in d.metrics


def test_in_position_holds_or_closes_only():
    df = synthetic_bars(n=600, seed=3)
    store = EdgeStore(SETTINGS.stats, SETTINGS.costs)
    eng = DecisionEngine(SETTINGS, store, RiskManager(SETTINGS.risk), PARAMS)
    ts = df.index[-1].to_pydatetime()
    d = eng.decide(Bars(ts, df.open.values, df.high.values, df.low.values, df.close.values), position_qty=1)
    assert d.action in (Action.NO_TRADE, Action.CLOSE_POSITION)
    eng.risk.engage_kill_switch("test")
    d = eng.decide(Bars(ts, df.open.values, df.high.values, df.low.values, df.close.values), position_qty=1)
    assert d.action is Action.CLOSE_POSITION


def test_warmup_and_stale_data():
    df = synthetic_bars(n=600, seed=4)
    eng = DecisionEngine(SETTINGS, EdgeStore(SETTINGS.stats, SETTINGS.costs), RiskManager(SETTINGS.risk), PARAMS)
    ts = df.index[-1].to_pydatetime()
    short = df.iloc[:50]
    assert eng.decide(Bars(ts, short.open.values, short.high.values, short.low.values,
                           short.close.values)).action is Action.NO_TRADE
    d = eng.decide(Bars(ts, df.open.values, df.high.values, df.low.values, df.close.values), data_stale=True)
    assert d.action is Action.NO_TRADE and "UNSTABLE" in d.reasons[0]
