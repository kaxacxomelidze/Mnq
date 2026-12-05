"""Step 8: operator API, webhook safety, dashboard."""
from datetime import datetime, timedelta, timezone

import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient

from mnq.api.app import AppContext, create_app
from mnq.config import RiskConfig, Settings
from mnq.execution.manager import ExecutionManager
from mnq.execution.sim_broker import SimBroker
from mnq.risk.manager import RiskManager

NOW = datetime(2026, 1, 6, 15, 30, tzinfo=timezone.utc)


def client(secret="s3cret", token="tok", **kw):
    s = Settings(risk=RiskConfig())
    risk = RiskManager(s.risk)
    br = SimBroker()
    br.connect()
    got = []
    ctx = AppContext(s, risk, ExecutionManager(br, risk), webhook_secret=secret, operator_token=token,
                     clock=lambda: NOW, on_candidate=got.append, **kw)
    return TestClient(create_app(ctx)), ctx, got


def alert(**kw):
    bar_open = NOW - timedelta(minutes=1)
    d = {"passphrase": "s3cret", "symbol": "MNQ1!", "action": "LONG", "close": 20000.0,
         "bar_time": int(bar_open.timestamp() * 1000), "ev_lo_usd": 2.5, "n": 140}
    d.update(kw)
    return d


def test_health_and_state_expose_no_secrets():
    c, ctx, _ = client()
    h = c.get("/health").json()
    assert h["stage"] == "BACKTEST" and h["broker"]["simulated"] is True
    st = c.get("/api/state").json()
    assert "risk" in st and st["risk"]["max_daily_loss"] == 300
    assert "s3cret" not in str(h) + str(st) and "tok" not in str(h)
    assert "MNQ Probability Engine" in c.get("/").text


def test_webhook_accepts_once_and_is_never_an_order():
    c, ctx, got = client()
    r = c.post("/webhooks/tradingview", json=alert())
    assert r.status_code == 200 and r.json()["accepted"] and "not an order" in r.json()["note"]
    assert c.post("/webhooks/tradingview", json=alert()).json()["status"] == "duplicate"
    assert len(got) == 1 and "passphrase" not in got[0]
    assert not ctx.execution.orders                              # nothing sent to the broker


def test_webhook_rejections():
    c, ctx, _ = client()
    assert c.post("/webhooks/tradingview", json=alert(passphrase="nope")).status_code == 401
    old = int((NOW - timedelta(minutes=10)).timestamp() * 1000)
    assert c.post("/webhooks/tradingview", json=alert(bar_time=old)).status_code == 409
    assert c.post("/webhooks/tradingview", json=alert(action="BUY EVERYTHING")).status_code == 422
    assert c.post("/webhooks/tradingview", content=b"not json").status_code == 422
    c2, _, _ = client(secret="")
    assert c2.post("/webhooks/tradingview", json=alert()).status_code == 503
    c3, _, _ = client(enforce_ip=True)
    assert c3.post("/webhooks/tradingview", json=alert()).status_code == 403


def test_operator_controls_require_token():
    c, ctx, _ = client()
    assert c.post("/api/kill").status_code == 403
    assert c.post("/api/kill", headers={"X-Operator-Token": "bad"}).status_code == 403
    r = c.post("/api/kill?reason=test", headers={"X-Operator-Token": "tok"})
    assert r.status_code == 200 and ctx.risk.state.kill_switch
    r = c.post("/api/auto-trading?enabled=true", headers={"X-Operator-Token": "tok"})
    assert r.json()["operator_enabled"] and r.json()["stage"] == "BACKTEST"
    assert c.post("/api/release-kill?operator=me", headers={"X-Operator-Token": "tok"}).status_code == 200
    c2, _, _ = client(token="")
    assert c2.post("/api/kill", headers={"X-Operator-Token": ""}).status_code == 403
