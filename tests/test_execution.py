"""Step 7: order state machine, idempotency, protection, reconciliation, gates, paper loop."""
from datetime import datetime, timedelta, timezone

import pytest

from mnq.config import Mode, RiskConfig, Settings, StatsConfig, TradovateConfig
from mnq.data.synthetic import synthetic_bars
from mnq.decision.engine import EngineParams
from mnq.execution.gate import PaperEvidence, Stage, live_readiness, resolve_stage
from mnq.execution.manager import ExecutionManager, OrderStore
from mnq.execution.orders import Fill, IllegalTransition, Order, OrderState, OrderType, client_order_id
from mnq.execution.sim_broker import SimBroker
from mnq.features import FeatureParams
from mnq.research.build import build_edge_store
from mnq.risk.manager import RiskManager, TradeIntent
from mnq.runtime.paper import PaperTrader

S = OrderState
T0 = datetime(2026, 1, 6, 15, 0, tzinfo=timezone.utc)      # Tuesday 10:00 ET
M = timedelta(minutes=1)


def bar(b: SimBroker, k: int, o, h, l, c):
    b.on_bar(T0 + k * M, T0 + (k + 1) * M, o, h, l, c)
    return T0 + (k + 1) * M


def setup(**kw):
    risk = RiskManager(RiskConfig(max_risk_per_trade=200, max_daily_loss=1000))
    br = SimBroker(**kw)
    br.connect()
    return br, risk, ExecutionManager(br, risk)


INTENT = TradeIntent(1, 1, 30.0)


# ---------------------------------------------------------------- state machine
def test_state_machine_rules():
    o = Order("x", "MNQ", 1, 2, OrderType.MARKET)
    with pytest.raises(IllegalTransition):
        o.transition(S.FILLED, T0)                          # CREATED -> FILLED is illegal
    o.transition(S.SUBMITTED, T0)
    o.transition(S.ACKNOWLEDGED, T0)
    assert o.apply_fill(Fill("f1", "x", 1, 100.0, T0)) and o.state is S.PARTIALLY_FILLED
    assert not o.apply_fill(Fill("f1", "x", 1, 100.0, T0))  # duplicate fill ignored
    assert o.apply_fill(Fill("f2", "x", 1, 102.0, T0)) and o.state is S.FILLED and o.avg_fill_price == 101.0
    with pytest.raises(IllegalTransition):
        o.transition(S.CANCELLED, T0)                       # terminal
    with pytest.raises(IllegalTransition):
        Order("y", "MNQ", 1, 1, OrderType.MARKET, state=S.ACKNOWLEDGED).apply_fill(Fill("f", "y", 2, 1.0, T0))
    assert client_order_id("d1", "entry") == client_order_id("d1", "entry") != client_order_id("d2", "entry")


# ---------------------------------------------------------------- bracket lifecycle
def test_bracket_fill_protect_and_target():
    br, risk, ex = setup()
    ex.submit_bracket("d1", 1, 2, 10.0, 5.0, TradeIntent(1, 2, 12.0), T0)
    ex.process_events(T0)
    assert ex.orders[client_order_id("d1", "entry")].state is S.ACKNOWLEDGED
    t = bar(br, 0, 20000, 20001, 19999, 20000)           # entry fills at open + 1 tick
    ex.process_events(t)
    assert ex.position == 2 and ex.avg_entry == 20000.25
    stops = [o for o in ex.orders.values() if o.role == "stop"]
    assert stops and stops[0].price == 19995.25 and stops[0].qty == 2
    t = bar(br, 1, 20001, 20011, 20000, 20010)           # target 20010.25 traded through
    ex.process_events(t)
    assert ex.position == 0 and len(ex.closed_trades) == 1
    tr = ex.closed_trades[0]
    assert tr["gross_usd"] == pytest.approx(10.0 * 2 * 2) and tr["net_usd"] == pytest.approx(40 - 4 * 0.62)
    assert risk.state.total_realized == pytest.approx(tr["net_usd"])
    assert all(o.is_terminal for o in ex.orders.values())  # OCO sibling cancelled
    assert br.pos == 0


def test_idempotent_resubmit_and_refusals():
    br, risk, ex = setup()
    ex.submit_bracket("d1", 1, 1, 10, 5, INTENT, T0)
    ex.submit_bracket("d1", 1, 1, 10, 5, INTENT, T0)
    assert len([o for o in ex.orders.values() if o.role == "entry"]) == 1
    assert ex.submit_bracket("d2", 1, 1, 10, 5, INTENT, T0) is None      # working entry exists
    assert any("DUPLICATE" in x for x in ex.events_log)


def test_lost_ack_goes_unknown_then_reconciles():
    br, risk, ex = setup()
    br.drop_next_acks = 1
    ex.submit_bracket("d1", 1, 1, 10, 5, INTENT, T0)
    ex.process_events(T0 + timedelta(seconds=10))
    e = ex.orders[client_order_id("d1", "entry")]
    assert e.state is S.UNKNOWN and risk.state.execution_uncertain
    assert risk.evaluate(INTENT, T0).approved is False                 # entries blocked
    t = bar(br, 0, 20000, 20001, 19999, 20000)                       # the order was live and fills
    ex.process_events(t)                                               # fill event arrives
    assert e.state is S.FILLED and ex.position == 1
    ex.process_events(t)                                               # children acked
    assert ex.reconcile(t) == [] and not risk.state.execution_uncertain


def test_reconcile_books_missed_fill():
    br, risk, ex = setup()
    br.drop_next_acks = 1
    ex.submit_bracket("d1", 1, 1, 10, 5, INTENT, T0)
    br.on_bar(T0, T0 + M, 20000, 20001, 19999, 20000)
    br.poll_events()                                                   # events lost (e.g. disconnect)
    ex.check_timeouts(T0 + timedelta(seconds=10))
    issues = ex.reconcile(T0 + M)
    assert ex.position == 1 and ex.orders[client_order_id("d1", "entry")].state is S.FILLED
    assert ex.reconcile(T0 + M + timedelta(seconds=1)) == []           # after children acked


def test_rejected_stop_triggers_emergency_flatten():
    br, risk, ex = setup()
    ex.submit_bracket("d1", 1, 1, 10, 5, INTENT, T0)
    ex.process_events(T0)
    t = bar(br, 0, 20000, 20001, 19999, 20000)
    br.reject_prob = 1.0                                               # children get rejected
    ex.process_events(t)
    assert risk.state.kill_switch and any("EMERGENCY" in x for x in ex.events_log)
    br.reject_prob = 0.0
    exits = [o for o in ex.orders.values() if o.role == "exit"]
    assert exits                                                       # flatten order sent


def test_unprotected_position_resend_then_flatten():
    br, risk, ex = setup()
    ex.submit_bracket("d1", 1, 1, 10, 5, INTENT, T0)
    ex.process_events(T0)
    t = bar(br, 0, 20000, 20001, 19999, 20000)
    br.drop_next_acks = 10                                             # stop acks never arrive
    ex.process_events(t)
    ex.check_timeouts(t + timedelta(seconds=4))
    assert any("re-sending stop" in x for x in ex.events_log)
    ex.check_timeouts(t + timedelta(seconds=8))
    assert risk.state.kill_switch


def test_disconnect_blocks_and_store_survives_restart(tmp_path):
    store = OrderStore(tmp_path / "orders.db")
    risk = RiskManager(RiskConfig())
    br = SimBroker()
    br.connect()
    ex = ExecutionManager(br, risk, store=store)
    br.disconnect()
    assert ex.submit_bracket("d1", 1, 1, 10, 5, INTENT, T0) is None
    br.connect()
    ex.submit_bracket("d1", 1, 1, 10, 5, INTENT, T0)
    risk2 = RiskManager(RiskConfig())
    ex2 = ExecutionManager(br, risk2, store=OrderStore(tmp_path / "orders.db"))
    assert risk2.state.execution_uncertain                            # non-terminal orders on restart
    assert ex2.submit_bracket("d1", 1, 1, 10, 5, INTENT, T0) is None or \
        any("DUPLICATE" in x for x in ex2.events_log)


# ---------------------------------------------------------------- gates
def test_stage_gates():
    ev = PaperEvidence(days=30, trades=40, reconcile_mismatches=0, unknown_orders=0, emergency_flattens=0)
    assert live_readiness(ev)[0]
    assert not live_readiness(PaperEvidence(5, 3, 1, 0, 0))[0]
    st, why = resolve_stage(Settings(mode=Mode.PAPER), True, True, True, ev)
    assert st is Stage.PAPER and any("live not enabled" in w for w in why)
    from mnq.config import Secret
    live = Settings(mode=Mode.LIVE, live_confirmed=True,
                    tradovate=TradovateConfig(username="u", password=Secret("p"), cid="1", secret=Secret("s")))
    assert resolve_stage(live, True, True, True, ev)[0] is Stage.LIVE
    assert resolve_stage(live, False, True, True, ev)[0] is Stage.PAPER
    assert resolve_stage(live, True, False, True, ev)[0] is Stage.PAPER
    assert resolve_stage(live, True, True, True, None)[0] is Stage.PAPER
    assert resolve_stage(Settings(), True, True, True, ev)[0] is Stage.BACKTEST


# ---------------------------------------------------------------- paper loop
def test_paper_loop_drift_market():
    FP = FeatureParams(vol_rank_window=120, regime_window=60, ewma_warmup=150)
    P = EngineParams(features=FP, brackets=((1.0, 1.0), (2.0, 1.0)), condition_on_session=False)
    st = Settings(risk=RiskConfig(max_daily_loss=1000, max_risk_per_trade=200, max_drawdown=3000,
                                  max_consecutive_losses=50), stats=StatsConfig(min_samples=100, forgetting=1.0))
    df = synthetic_bars(n=8500, drift_per_bar=0.00025, sigma_per_bar=0.0006, seed=12)
    store = build_edge_store(df.iloc[:7000], st, P)
    pt = PaperTrader(st, store, P)
    rep = pt.run(df, 7000)
    assert rep.entries_sent > 3 and rep.closed_trades
    assert rep.emergency_flattens == 0 and rep.reconcile_mismatches == 0
    assert pt.risk.state.total_realized == pytest.approx(sum(t["net_usd"] for t in rep.closed_trades))
    # broker cash agrees with internal accounting (no open position at a reconcile point)
    if pt.exec.position == 0:
        assert pt.broker.account_equity() == pytest.approx(st.risk.account_equity + pt.risk.state.total_realized)
