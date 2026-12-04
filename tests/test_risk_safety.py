"""Audit Step 1: restart safety, account sync, day roll, calendar, funded rules, post-fill."""
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from mnq import calendar as cal
from mnq.config import RiskConfig
from mnq.risk.manager import RiskManager, TradeIntent
from mnq.risk.store import RiskStateError, RiskStateStore
from mnq.session import (FUTURES_SESSION, OPTIONS_SESSION, entry_allowed, is_market_open, must_flatten,
                         session_bucket)

T0 = datetime(2026, 1, 6, 15, 0, tzinfo=timezone.utc)      # Tue 10:00 ET
CFG = RiskConfig(max_daily_loss=300, max_drawdown=1500, max_consecutive_losses=3)


def test_restart_does_not_reset_limits(tmp_path):
    p = tmp_path / "risk.sqlite"
    r = RiskManager(CFG, store=RiskStateStore(p, allow_init=True))
    r.record_closed_trade(-150, T0)
    r.record_closed_trade(-160, T0)
    assert r.state.day_locked
    r.engage_kill_switch("operator test")
    r.store.close()
    # "restart": brand-new manager, config says nothing about the past
    r2 = RiskManager(CFG, store=RiskStateStore(p))
    assert r2.state.day_locked and r2.state.kill_switch
    assert r2.state.consecutive_losses == 2
    assert r2.state.equity == pytest.approx(10_000 - 310)
    assert any("KILL SWITCH" in e for e in r2.state.events)
    assert not r2.evaluate(TradeIntent(1, 1, 20), T0).approved


def test_cooldown_survives_restart(tmp_path):
    p = tmp_path / "r.sqlite"
    r = RiskManager(CFG, store=RiskStateStore(p, allow_init=True))
    for _ in range(3):
        r.record_closed_trade(-10, T0)
    r.store.close()
    r2 = RiskManager(CFG, store=RiskStateStore(p))
    assert r2.state.cooldown_until is not None
    assert not r2.evaluate(TradeIntent(1, 1, 20), T0 + timedelta(minutes=5)).approved


def test_empty_store_refused_without_explicit_init(tmp_path):
    with pytest.raises(RiskStateError):
        RiskManager(CFG, store=RiskStateStore(tmp_path / "new.sqlite"))


def test_corrupt_store_refused(tmp_path):
    p = tmp_path / "c.sqlite"
    r = RiskManager(CFG, store=RiskStateStore(p, allow_init=True))
    r.store.close()
    con = sqlite3.connect(p)
    con.execute("UPDATE risk_state SET state_json = '{not json'")
    con.commit()
    con.close()
    with pytest.raises(RiskStateError):
        RiskManager(CFG, store=RiskStateStore(p))


def test_account_sync_required_in_live_like_mode(tmp_path):
    r = RiskManager(CFG, require_account_sync=True)
    v = r.evaluate(TradeIntent(1, 1, 20), T0)
    assert not v.approved and "account state unknown" in v.reasons[0]
    r.mark_account_synced(9_800, 0, 0)
    assert r.state.equity == pytest.approx(9_800)
    assert r.evaluate(TradeIntent(1, 1, 20), T0).approved
    r.mark_account_unknown("websocket dropped")
    assert not r.evaluate(TradeIntent(1, 1, 20), T0).approved


def test_restart_requires_resync(tmp_path):
    p = tmp_path / "s.sqlite"
    r = RiskManager(CFG, store=RiskStateStore(p, allow_init=True), require_account_sync=True)
    r.mark_account_synced(10_000, 0, 0)
    r.store.close()
    r2 = RiskManager(CFG, store=RiskStateStore(p), require_account_sync=True)
    assert not r2.state.account_state_known


def test_day_roll_in_flatten_query():
    r = RiskManager(CFG)
    r.record_closed_trade(-310, T0)
    assert r.flatten_required(T0)[0]
    nxt = T0 + timedelta(days=1)
    assert not r.flatten_required(nxt)[0]
    assert not r.state.day_locked


def test_calendar_and_sessions():
    xmas = datetime(2026, 12, 25, 15, 0, tzinfo=timezone.utc)
    assert not is_market_open(xmas)
    eve_open = datetime(2026, 12, 24, 15, 0, tzinfo=timezone.utc)       # 10:00 ET early-close day
    assert is_market_open(eve_open)
    assert not entry_allowed(eve_open)[0]
    assert not is_market_open(datetime(2026, 12, 24, 18, 30, tzinfo=timezone.utc))  # 13:30 ET
    assert must_flatten(datetime(2026, 12, 24, 17, 50, tzinfo=timezone.utc))        # 12:50 ET
    assert not must_flatten(datetime(2026, 12, 24, 17, 50, tzinfo=timezone.utc), OPTIONS_SESSION)
    gf = datetime(2026, 4, 3, 15, 0, tzinfo=timezone.utc)
    assert not is_market_open(gf)
    uncovered = datetime(2030, 1, 8, 15, 0, tzinfo=timezone.utc)
    ok, why = entry_allowed(uncovered)
    assert not ok and "does not cover" in why
    assert session_bucket(T0) == "RTH_OPEN"
    assert all(d.weekday() < 5 for d in cal.FULL | cal.EARLY)


def test_options_session_never_flattens_daily():
    late = datetime(2026, 1, 6, 21, 56, tzinfo=timezone.utc)   # 16:56 ET
    assert must_flatten(late, FUTURES_SESSION)
    assert not must_flatten(late, OPTIONS_SESSION)


def test_eod_trailing_drawdown_updates_only_at_day_close():
    cfg = RiskConfig(max_daily_loss=5000, max_drawdown=1000, drawdown_mode="eod_trailing")
    r = RiskManager(cfg)
    r.record_closed_trade(600, T0)
    r.update_unrealized(300, T0)
    assert r.drawdown_floor == pytest.approx(9_000)            # unchanged intraday
    r.update_unrealized(0, T0)
    r.on_clock(T0 + timedelta(days=1))
    assert r.drawdown_floor == pytest.approx(9_600)            # peak 10,600 at EOD


def test_trailing_lock():
    cfg = RiskConfig(max_daily_loss=5000, max_drawdown=1000, drawdown_mode="intraday_trailing",
                     drawdown_lock=10_000)
    r = RiskManager(cfg)
    r.record_closed_trade(3000, T0)
    assert r.drawdown_floor == pytest.approx(10_000)           # trailed to 12,000 but locked at 10,000


def test_post_fill_validation():
    r = RiskManager(CFG)
    intent = TradeIntent(1, 2, 40.0)
    assert r.on_fill(intent, 2, 40.0) == []
    alerts = r.on_fill(intent, 3, 45.0)
    assert any("worse than intent" in a for a in alerts) and any("exceeds max risk" in a for a in alerts)


def test_options_exposure_cap():
    r = RiskManager(RiskConfig(max_options_loss_in_use=300), OPTIONS_SESSION)
    r.update_position(0, 0, options_loss_in_use=250)
    v = r.evaluate(TradeIntent(1, 1, 90.0, kind="options"), T0)
    assert not v.approved
    v2 = r.evaluate(TradeIntent(1, 1, 40.0, kind="options"), T0)
    assert v2.approved
