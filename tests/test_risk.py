from datetime import datetime, timedelta, timezone

import pytest

from mnq.config import RiskConfig
from mnq.risk.manager import RiskManager, TradeIntent
from mnq.session import entry_allowed, is_market_open, must_flatten, trading_day

T0 = datetime(2026, 1, 6, 15, 0, tzinfo=timezone.utc)      # Tue 10:00 ET
CFG = RiskConfig(account_equity=10_000, max_risk_per_trade=100, max_daily_loss=300, max_drawdown=1_000,
                 max_contracts=5, max_positions=1, max_consecutive_losses=3, cooldown_minutes=30)


def rm(**kw):
    return RiskManager(RiskConfig(**{**CFG.__dict__, **kw}))


def test_session():
    assert is_market_open(T0)
    assert not is_market_open(datetime(2026, 1, 10, 15, tzinfo=timezone.utc))       # Saturday
    assert not is_market_open(datetime(2026, 1, 6, 22, 30, tzinfo=timezone.utc))    # 17:30 ET halt
    assert entry_allowed(T0)[0]
    assert not entry_allowed(datetime(2026, 1, 6, 14, 30, tzinfo=timezone.utc))[0]  # 09:30 ET auction
    assert must_flatten(datetime(2026, 1, 6, 21, 56, tzinfo=timezone.utc))          # 16:56 ET
    assert trading_day(datetime(2026, 1, 6, 23, 30, tzinfo=timezone.utc)).day == 7  # 18:30 ET -> next day
    with pytest.raises(ValueError):
        is_market_open(datetime(2026, 1, 6, 15))


def test_approves_within_limits_and_clips():
    r = rm()
    v = r.evaluate(TradeIntent(1, 10, 20.0), T0)
    assert v.approved and v.contracts == 5          # max_contracts / max risk 100/20
    v = r.evaluate(TradeIntent(1, 10, 40.0), T0)
    assert v.contracts == 2                         # floor(100/40)


def test_risk_per_contract_above_cap_vetoes():
    v = rm().evaluate(TradeIntent(1, 1, 150.0), T0)
    assert not v.approved


def test_daily_loss_locks_day_and_resets_next_day():
    r = rm()
    for _ in range(2):
        r.record_closed_trade(-150, T0)
    assert r.state.day_locked
    assert not r.evaluate(TradeIntent(1, 1, 20), T0 + timedelta(hours=1)).approved
    assert r.flatten_required(T0)[0]
    nxt = T0 + timedelta(days=1)
    r.state.cooldown_until = None
    assert r.evaluate(TradeIntent(1, 1, 20), nxt).approved


def test_remaining_daily_allowance_limits_size():
    r = rm()
    r.record_closed_trade(-250, T0)                  # 50 left
    v = r.evaluate(TradeIntent(1, 5, 20.0), T0)
    assert v.approved and v.contracts == 2


def test_consecutive_loss_cooldown():
    r = rm(max_daily_loss=1000, max_drawdown=5000)
    for _ in range(3):
        r.record_closed_trade(-10, T0)
    assert not r.evaluate(TradeIntent(1, 1, 20), T0 + timedelta(minutes=10)).approved
    assert r.evaluate(TradeIntent(1, 1, 20), T0 + timedelta(minutes=31)).approved
    r.record_closed_trade(+5, T0 + timedelta(minutes=40))
    assert r.state.consecutive_losses == 0


def test_drawdown_triggers_kill_switch_and_blocks_release():
    r = rm(max_daily_loss=5000, max_risk_per_trade=100)
    r.record_closed_trade(-1000, T0)
    assert r.state.kill_switch
    assert not r.evaluate(TradeIntent(1, 1, 20), T0).approved
    with pytest.raises(RuntimeError):
        r.release_kill_switch("ops")


def test_trailing_drawdown_moves_with_peak():
    r = rm(trailing_drawdown=True, max_daily_loss=5000)
    r.record_closed_trade(500, T0)
    assert r.drawdown_floor == pytest.approx(9_500)
    r.update_unrealized(300)
    assert r.drawdown_floor == pytest.approx(9_800)


def test_uncertain_execution_and_stale_data_block():
    r = rm()
    r.set_execution_uncertain(True, "order ack timeout")
    assert not r.evaluate(TradeIntent(1, 1, 20), T0).approved
    r.set_execution_uncertain(False)
    r.set_data_stale(True)
    assert not r.evaluate(TradeIntent(1, 1, 20), T0).approved


def test_max_positions():
    r = rm()
    r.update_position(1, 2)
    assert not r.evaluate(TradeIntent(1, 1, 20), T0).approved


def test_consistency_rule():
    r = rm(funded_profit_target=1000, funded_consistency_pct=0.3, max_daily_loss=300)
    r.record_closed_trade(310, T0)
    assert r.state.day_locked
    assert not r.evaluate(TradeIntent(1, 1, 20), T0).approved


def test_never_increases_size():
    v = rm().evaluate(TradeIntent(1, 1, 5.0), T0)
    assert v.contracts == 1
