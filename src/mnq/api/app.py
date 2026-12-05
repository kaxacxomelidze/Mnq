"""Operator API, TradingView webhook receiver and dashboard (spec Phase 14-15, ARCHITECTURE §7.5).

Security model
- Read-only endpoints (/health, /api/state, dashboard) expose no secrets.
- Mutating endpoints need header `X-Operator-Token` == MNQ_OPERATOR_TOKEN (constant-time compare).
  If MNQ_OPERATOR_TOKEN is unset, every mutating endpoint is DISABLED (403).
- Webhook: passphrase in the JSON body must equal MNQ_WEBHOOK_SECRET (TradingView cannot send
  custom headers). If unset, the webhook is disabled (503). Optional source-IP allowlist.
  An alert is only a CANDIDATE: it is recorded and handed to the engine, which re-evaluates it
  with its own data, costs and risk manager. The webhook never places an order.
- Duplicates (symbol + bar_time + action) and stale alerts (> max_age_bars) are rejected.
"""
from __future__ import annotations

import hmac
import os
from collections import OrderedDict, deque
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from mnq.config import Settings, load_settings
from mnq.execution.gate import PaperEvidence, Stage, resolve_stage
from mnq.risk.manager import RiskManager

TRADINGVIEW_IPS = ("52.89.214.238", "34.212.75.30", "54.218.53.128", "52.32.178.7")   # VERIFY: TradingView docs


class TVAlert(BaseModel):
    source: str = "tradingview"
    kind: str = "candidate"
    model: str = ""
    passphrase: str = ""
    symbol: str
    action: str = Field(pattern="^(LONG|SHORT|NO TRADE|CLOSE)$")
    close: float
    tp_points: float | None = None
    sl_points: float | None = None
    contracts: int | None = None
    ev_lo_usd: float | None = None
    p_lo: float | None = None
    n: float | None = None
    regime: str | None = None
    bar_time: int                      # ms since epoch, bar OPEN time (TradingView `time`)


@dataclass
class AppContext:
    settings: Settings
    risk: RiskManager
    execution: object | None = None              # ExecutionManager (paper/live)
    data_source: str = "none"
    last_bar_ts: datetime | None = None
    decisions: deque = field(default_factory=lambda: deque(maxlen=50))
    candidates: deque = field(default_factory=lambda: deque(maxlen=200))
    alerts: deque = field(default_factory=lambda: deque(maxlen=200))
    operator_enabled: bool = False
    paper_evidence: PaperEvidence | None = None
    webhook_secret: str = ""
    operator_token: str = ""
    enforce_ip: bool = False
    allowed_ips: tuple[str, ...] = TRADINGVIEW_IPS
    bar_length: timedelta = timedelta(minutes=1)
    max_age_bars: int = 2
    on_candidate: Callable[[dict], None] | None = None
    clock: Callable[[], datetime] = lambda: datetime.now(timezone.utc)
    _seen: OrderedDict = field(default_factory=OrderedDict)

    def alert(self, level: str, msg: str) -> None:
        self.alerts.appendleft({"ts": self.clock().isoformat(), "level": level, "msg": msg})

    def stage(self) -> tuple[Stage, list[str]]:
        br = getattr(self.execution, "broker", None)
        return resolve_stage(self.settings, self.operator_enabled, bool(br is not None and not br.is_simulated),
                             bool(br is not None and br.connected), self.paper_evidence)


def _check_operator(ctx: AppContext, token: str | None) -> None:
    if not ctx.operator_token:
        raise HTTPException(403, "operator actions disabled: MNQ_OPERATOR_TOKEN not set")
    if not token or not hmac.compare_digest(token.encode(), ctx.operator_token.encode()):
        raise HTTPException(403, "invalid operator token")


def create_app(ctx: AppContext) -> FastAPI:
    app = FastAPI(title="MNQ Probability Engine", version="0.2")
    app.state.ctx = ctx

    @app.get("/health")
    def health():
        stage, why = ctx.stage()
        br = getattr(ctx.execution, "broker", None)
        age = (ctx.clock() - ctx.last_bar_ts).total_seconds() if ctx.last_bar_ts else None
        return {"mode": ctx.settings.mode.value, "stage": stage.value, "stage_reasons": why,
                "broker": None if br is None else {"name": br.name, "simulated": br.is_simulated,
                                                   "connected": br.connected},
                "data_source": ctx.data_source, "last_bar_age_s": age,
                "webhook_enabled": bool(ctx.webhook_secret), "operator_actions_enabled": bool(ctx.operator_token)}

    @app.get("/api/state")
    def state():
        ex = ctx.execution
        stage, why = ctx.stage()
        rs = ctx.risk.snapshot()
        orders = []
        if ex is not None:
            orders = [{"cl_ord_id": o.cl_ord_id, "role": o.role, "side": o.side, "qty": o.qty, "type": o.type.value,
                       "price": o.price, "state": o.state.value, "filled": o.filled_qty, "avg": o.avg_fill_price}
                      for o in list(ex.orders.values())[-30:]]
        cfg = ctx.settings.risk
        return {
            "ts": ctx.clock().isoformat(), "stage": stage.value, "stage_reasons": why,
            "operator_enabled": ctx.operator_enabled,
            "risk": {**rs, "max_daily_loss": cfg.max_daily_loss, "max_drawdown": cfg.max_drawdown,
                     "current_drawdown": max(0.0, rs["peak_equity"] - (rs["equity"] + rs["unrealized"])),
                     "max_risk_per_trade": cfg.max_risk_per_trade, "max_consecutive_losses": cfg.max_consecutive_losses},
            "position": None if ex is None else {"qty": ex.position, "avg_entry": ex.avg_entry},
            "orders": orders,
            "closed_trades": [] if ex is None else ex.closed_trades[-20:],
            "execution_log": [] if ex is None else ex.events_log[-30:],
            "decisions": list(ctx.decisions)[:20],
            "candidates": list(ctx.candidates)[:20],
            "alerts": list(ctx.alerts)[:30],
            "data": {"source": ctx.data_source,
                     "last_bar": ctx.last_bar_ts.isoformat() if ctx.last_bar_ts else None},
        }

    @app.post("/api/kill")
    def kill(reason: str = "operator", x_operator_token: str | None = Header(None)):
        _check_operator(ctx, x_operator_token)
        ctx.risk.engage_kill_switch(f"operator: {reason}")
        ctx.operator_enabled = False
        if ctx.execution is not None:
            ctx.execution.flatten(ctx.clock(), "operator kill switch")
        ctx.alert("critical", f"kill switch engaged by operator: {reason}")
        return {"kill_switch": True}

    @app.post("/api/release-kill")
    def release(operator: str, x_operator_token: str | None = Header(None)):
        _check_operator(ctx, x_operator_token)
        try:
            ctx.risk.release_kill_switch(operator)
        except RuntimeError as e:
            raise HTTPException(409, str(e))
        ctx.alert("warning", f"kill switch released by {operator}")
        return {"kill_switch": False}

    @app.post("/api/auto-trading")
    def auto_trading(enabled: bool, x_operator_token: str | None = Header(None)):
        _check_operator(ctx, x_operator_token)
        ctx.operator_enabled = bool(enabled)
        ctx.alert("warning", f"operator auto-trading switch -> {'ON' if enabled else 'OFF'}")
        stage, why = ctx.stage()
        return {"operator_enabled": ctx.operator_enabled, "stage": stage.value, "stage_reasons": why}

    @app.post("/webhooks/tradingview")
    async def tradingview(request: Request):
        if not ctx.webhook_secret:
            raise HTTPException(503, "webhook disabled: MNQ_WEBHOOK_SECRET not set")
        ip = request.headers.get("cf-connecting-ip") or (request.client.host if request.client else "")
        if ctx.enforce_ip and ip not in ctx.allowed_ips:
            raise HTTPException(403, "source IP not allowed")
        try:
            body = TVAlert.model_validate(await request.json())
        except Exception as e:                                  # malformed => 422, never processed
            raise HTTPException(422, f"invalid alert: {type(e).__name__}")
        if not hmac.compare_digest(body.passphrase.encode(), ctx.webhook_secret.encode()):
            ctx.alert("warning", "webhook with wrong passphrase rejected")
            raise HTTPException(401, "bad passphrase")
        now = ctx.clock()
        bar_open = datetime.fromtimestamp(body.bar_time / 1000, tz=timezone.utc)
        age = now - (bar_open + ctx.bar_length)
        if age > ctx.max_age_bars * ctx.bar_length:
            raise HTTPException(409, f"stale alert: {age.total_seconds():.0f}s after bar close")
        if age < -ctx.bar_length:
            raise HTTPException(409, "alert from the future (clock skew)")
        key = (body.symbol, body.bar_time, body.action)
        if key in ctx._seen:
            return {"status": "duplicate", "accepted": False}
        ctx._seen[key] = now
        while len(ctx._seen) > 5000:
            ctx._seen.popitem(last=False)
        cand = body.model_dump(exclude={"passphrase"})
        cand.update(received=now.isoformat(), status="candidate (engine will re-evaluate; not an order)")
        ctx.candidates.appendleft(cand)
        if ctx.on_candidate:
            ctx.on_candidate(cand)
        return {"status": "candidate recorded", "accepted": True,
                "note": "not an order: the engine re-evaluates with its own data and risk limits"}

    @app.get("/", response_class=HTMLResponse)
    def dashboard():
        return (Path(__file__).with_name("dashboard.html")).read_text(encoding="utf-8")

    return app


def app_from_env() -> FastAPI:
    """uvicorn --factory mnq.api.app:app_from_env  (paper/backtest only unless all live gates pass)."""
    from mnq.execution.manager import ExecutionManager
    from mnq.execution.sim_broker import SimBroker

    s = load_settings()
    risk = RiskManager(s.risk)
    br = SimBroker(s.costs, start_equity=s.risk.account_equity)
    br.connect()
    ctx = AppContext(s, risk, ExecutionManager(br, risk, s.costs), data_source="none (no feed attached)",
                     webhook_secret=os.environ.get("MNQ_WEBHOOK_SECRET", ""),
                     operator_token=os.environ.get("MNQ_OPERATOR_TOKEN", ""),
                     enforce_ip=os.environ.get("MNQ_WEBHOOK_ENFORCE_IPS", "0") == "1")
    return create_app(ctx)
