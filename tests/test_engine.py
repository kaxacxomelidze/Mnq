"""End-to-end checks of labeling -> edge store -> decision engine on SYNTHETIC data.

Negative control: a driftless random walk has no edge; the engine must not trade.
Positive control: a market with an injected drift; the engine must find the long edge.
"""
from datetime import timedelta, timezone

import numpy as np
import pytest

from mnq.config import RiskConfig, Settings, StatsConfig
from mnq.data.synthetic import synthetic_bars
from mnq.decision.engine import Action, Bars, DecisionEngine, EngineParams, LookAheadError, compute_features
from mnq.events import EventCalendar, ScheduledEvent
from mnq.features import FeatureParams
from mnq.research.build import build_edge_store, historical_features
from mnq.research.edge_store import EdgeStore, EVState, SetupKey
from mnq.research.labeling import label_event, triple_barrier
from mnq.risk.manager import RiskManager

FP = FeatureParams(vol_rank_window=120, regime_window=60, ewma_warmup=150)
PARAMS = EngineParams(features=FP, brackets=((1.0, 1.0), (2.0, 1.0)), condition_on_session=False)
SETTINGS = Settings(risk=RiskConfig(max_daily_loss=1000, max_risk_per_trade=200, max_drawdown=3000),
                    stats=StatsConfig(min_samples=100, forgetting=1.0))


def window(df, i, p=PARAMS):
    return df.iloc[max(0, i - p.min_bars - 5):i + 1]


def run_engine(df, store, start, p=PARAMS, step=7):
    eng = DecisionEngine(SETTINGS, store, RiskManager(SETTINGS.risk), p)
    return [eng.decide(Bars.from_frame(window(df, i, p))) for i in range(start, len(df), step)]


# ---------------------------------------------------------------- labeling
O = np.array([100, 100, 100, 100, 100.0])
C = np.array([100, 100, 101, 100, 100.0])
A = np.full(5, 2.0)


def test_triple_barrier_trade_through_and_ambiguity():
    h = np.array([100, 100, 103, 100, 100.0])
    l = np.array([100, 100, 99.5, 100, 100.0])
    lab = triple_barrier(O, h, l, C, A, 1, 1.0, 1.0, horizon=2)
    assert lab.label[0] == 1 and lab.exit_points[0] == 2.0          # TP 102 traded through at 103
    touch = triple_barrier(O, np.array([100, 100, 102, 100, 100.0]), l, C, A, 1, 1.0, 1.0, horizon=2)
    assert touch.label[0] == 0                                       # touch is NOT a fill
    through = triple_barrier(O, np.array([100, 100, 102.25, 100, 100.0]), l, C, A, 1, 1.0, 1.0, horizon=2)
    assert through.label[0] == 1                                     # 1 tick through = fill
    both = triple_barrier(O, h, np.array([100, 100, 97, 100, 100.0]), C, A, 1, 1.0, 1.0, 2)
    assert both.label[0] == -1 and both.ambiguous[0]                 # same bar: conservative + flagged
    assert np.isnan(lab.label[-1]) and np.isnan(lab.label[-2])       # incomplete future: unlabeled


def test_tick_data_resolves_ambiguity():
    h = np.array([100, 100, 103, 100, 100.0])
    l = np.array([100, 100, 97, 100, 100.0])
    ticks = {2: np.array([100.5, 102.5, 98.0])}                       # through TP before SL
    ev = label_event(O, h, l, C, 0, 1, 2.0, 2.0, 2, tick_prices=ticks)
    assert ev.label == 1 and ev.resolved_by_ticks and not ev.ambiguous
    ev2 = label_event(O, h, l, C, 0, 1, 2.0, 2.0, 2, tick_prices={2: np.array([99.0, 97.5, 103.0])})
    assert ev2.label == -1 and ev2.resolved_by_ticks


def test_gap_through_stop_fills_at_open():
    o = np.array([100, 100, 95, 95, 95.0])
    h = np.array([100, 100.5, 96, 96, 96.0])
    l = np.array([100, 99.5, 94, 94, 94.0])
    ev = label_event(o, h, l, o, 0, 1, 2.0, 2.0, 3)
    assert ev.label == -1 and ev.exit_points == -5.0                 # opened at 95, stop was 98
    assert ev.mae_points >= 5.0


def test_unknown_setup_is_never_traded():
    store = EdgeStore(SETTINGS.stats, SETTINGS.costs)
    est = store.estimate(SetupKey(1, "UNKNOWN", "NORMAL", "ALL", 1.0, 1.0), 20, 20)
    assert est.n == 0 and est.ev_usd < 0 and est.ev_state == EVState.NEGATIVE


# ---------------------------------------------------------------- timestamps & parity
def test_bars_from_frame_sets_decision_time_and_guards_lookahead():
    df = synthetic_bars(n=50, seed=2)
    b = Bars.from_frame(df)
    assert b.ts == df.index[-1].to_pydatetime() + timedelta(minutes=1)
    with pytest.raises(LookAheadError):
        Bars.from_frame(df, decision_ts=df.index[-1].to_pydatetime() + timedelta(seconds=30))
    with pytest.raises(ValueError):
        Bars.from_frame(df.iloc[::-1])


def test_feature_parity_research_vs_live():
    df = synthetic_bars(n=PARAMS.min_bars * 3, seed=5)
    H = historical_features(df, PARAMS)
    for i in range(PARAMS.min_bars + 10, len(df), 37):
        f = compute_features(Bars.from_frame(window(df, i)), PARAMS)
        assert f.atr == pytest.approx(H.atr.iat[i], rel=1e-9)
        assert f.vol_percentile == pytest.approx(H.vol_pct.iat[i], abs=1e-12)
        assert f.vol_bucket.value == H.vol_bucket.iat[i]
        assert f.regime.regime.value == H.regime.iat[i]


# ---------------------------------------------------------------- controls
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
    assert d.ev_lo_usd > SETTINGS.stats.min_edge_usd and d.contracts >= 1 and d.sl_points > 0
    for k in ("risk_verdict", "sizing", "ev_breakdown", "provenance"):
        assert k in d.metrics
    bd = d.metrics["ev_breakdown"]
    for k in ("p_win", "p_loss", "commission_usd", "spread_cost_usd", "expected_slippage_usd",
              "ev_per_contract_usd", "ev_pct_of_risk", "contracts"):
        assert k in bd
    assert d.metrics["provenance"]["data_start"] is not None


def test_in_position_holds_or_closes_only():
    df = synthetic_bars(n=PARAMS.min_bars + 50, seed=3)
    store = EdgeStore(SETTINGS.stats, SETTINGS.costs)
    eng = DecisionEngine(SETTINGS, store, RiskManager(SETTINGS.risk), PARAMS)
    d = eng.decide(Bars.from_frame(df), position_qty=1)
    assert d.action in (Action.NO_TRADE, Action.CLOSE_POSITION)
    eng.risk.engage_kill_switch("test")
    assert eng.decide(Bars.from_frame(df), position_qty=1).action is Action.CLOSE_POSITION


def test_warmup_and_stale_data():
    df = synthetic_bars(n=PARAMS.min_bars + 50, seed=4)
    eng = DecisionEngine(SETTINGS, EdgeStore(SETTINGS.stats, SETTINGS.costs), RiskManager(SETTINGS.risk), PARAMS)
    assert eng.decide(Bars.from_frame(df.iloc[:50])).action is Action.NO_TRADE
    d = eng.decide(Bars.from_frame(df), data_stale=True)
    assert d.action is Action.NO_TRADE and "UNSTABLE" in d.reasons[0]


def test_event_calendar_blocks_and_is_required():
    df = synthetic_bars(n=PARAMS.min_bars + 50, seed=6)
    b = Bars.from_frame(df)
    cal = EventCalendar([ScheduledEvent(b.ts + timedelta(minutes=5), "CPI", "high")],
                        covered_until=b.ts + timedelta(days=30))
    eng = DecisionEngine(SETTINGS, EdgeStore(SETTINGS.stats, SETTINGS.costs), RiskManager(SETTINGS.risk),
                         PARAMS, events=cal)
    d = eng.decide(b)
    if "UNSTABLE" not in d.reasons[0] and "insufficient" not in d.reasons[0]:
        assert "event blackout: CPI" in d.reasons[0]
    strict = EngineParams(features=FP, brackets=PARAMS.brackets, condition_on_session=False,
                          require_event_calendar=True)
    eng2 = DecisionEngine(SETTINGS, EdgeStore(SETTINGS.stats, SETTINGS.costs), RiskManager(SETTINGS.risk), strict)
    d2 = eng2.decide(b)
    if "UNSTABLE" not in d2.reasons[0] and "insufficient" not in d2.reasons[0]:
        assert "no economic-event calendar" in d2.reasons[0]
    assert cal.check(b.ts + timedelta(days=31))[0]              # beyond coverage => blocked


def test_session_conditioning_in_keys():
    df = synthetic_bars(n=3000, seed=8)
    p = EngineParams(features=FP, brackets=((1.0, 1.0),), condition_on_session=True)
    store = build_edge_store(df, SETTINGS, p)
    sessions = {k.session for k in store.keys()}
    assert sessions <= {"RTH_OPEN", "RTH_MID", "RTH_CLOSE", "ETH"} and len(sessions) >= 2
