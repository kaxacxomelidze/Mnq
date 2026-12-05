"""Execution manager: turns approved decisions into broker orders and keeps internal state honest
(audit A-01, ARCHITECTURE §7.3).

Rules
- Idempotency: cl_ord_id = hash(decision_id, leg). A decision already submitted is never sent again.
- Nothing is "filled" until the broker reports a fill. Positions and P/L come only from fills.
- Protection: after an entry fill, a STOP (and target) for the filled quantity is submitted at
  once (resized on later partial fills). If no acknowledged stop covers the position within
  `protect_timeout_s`, the stop is re-sent once; if still unprotected -> EMERGENCY FLATTEN + kill switch.
- Timeouts: an order without an ack after `ack_timeout_s` -> UNKNOWN, execution_uncertain = True
  (blocks new entries) until `reconcile()` resolves it against the broker.
- Reconcile: compares broker positions/orders with internal state; any mismatch keeps entries
  blocked and is logged; a broker position without a working stop is flattened.
"""
from __future__ import annotations

import json
import logging
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

from mnq.config import CostConfig
from mnq.execution.broker import Broker, BrokerEvent
from mnq.execution.orders import (OPEN, Fill, IllegalTransition, Order, OrderState, OrderType,
                                  client_order_id)
from mnq.instrument import MNQ, Instrument
from mnq.risk.manager import RiskManager, TradeIntent

log = logging.getLogger("mnq.execution")
S = OrderState


class OrderStore:
    """Append-only order event journal + current order snapshot (SQLite WAL)."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("CREATE TABLE IF NOT EXISTS orders (cl_ord_id TEXT PRIMARY KEY, decision_id TEXT, data TEXT)")
        self.db.execute("CREATE TABLE IF NOT EXISTS order_events (id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "ts TEXT, cl_ord_id TEXT, event TEXT)")
        self.db.commit()

    def save(self, o: Order) -> None:
        d = {k: getattr(o, k) for k in ("cl_ord_id", "symbol", "side", "qty", "price", "role", "group",
                                         "decision_id", "broker_id", "filled_qty", "avg_fill_price", "reject_reason")}
        d.update(type=o.type.value, state=o.state.value, fill_ids=sorted(o.fill_ids),
                 submitted_at=o.submitted_at.isoformat() if o.submitted_at else None)
        self.db.execute("INSERT OR REPLACE INTO orders VALUES (?,?,?)", (o.cl_ord_id, o.decision_id, json.dumps(d)))
        self.db.commit()

    def journal(self, ts: datetime, cl: str | None, event: str) -> None:
        self.db.execute("INSERT INTO order_events (ts, cl_ord_id, event) VALUES (?,?,?)", (ts.isoformat(), cl, event))
        self.db.commit()

    def load(self) -> dict[str, Order]:
        out = {}
        for (data,) in self.db.execute("SELECT data FROM orders"):
            d = json.loads(data)
            o = Order(d["cl_ord_id"], d["symbol"], d["side"], d["qty"], OrderType(d["type"]), d["price"], d["role"],
                      d["group"], d["decision_id"], d["broker_id"], S(d["state"]), d["filled_qty"],
                      d["avg_fill_price"], set(d["fill_ids"]),
                      submitted_at=datetime.fromisoformat(d["submitted_at"]) if d["submitted_at"] else None,
                      reject_reason=d["reject_reason"])
            out[o.cl_ord_id] = o
        return out

    def has_decision(self, decision_id: str) -> bool:
        return self.db.execute("SELECT 1 FROM orders WHERE decision_id=? LIMIT 1", (decision_id,)).fetchone() is not None


@dataclass
class _Bracket:
    decision_id: str
    direction: int
    tp_points: float
    sl_points: float
    intent: TradeIntent
    entry: str
    children: list[str] = field(default_factory=list)
    protect_deadline: datetime | None = None
    stop_resent: bool = False
    gen: int = 0


class ExecutionManager:
    def __init__(self, broker: Broker, risk: RiskManager, costs: CostConfig = CostConfig(),
                 instrument: Instrument = MNQ, symbol: str = "MNQ", store: OrderStore | None = None,
                 ack_timeout_s: float = 5.0, protect_timeout_s: float = 3.0):
        self.broker, self.risk, self.costs, self.inst, self.symbol = broker, risk, costs, instrument, symbol
        self.store = store
        self.ack_timeout = timedelta(seconds=ack_timeout_s)
        self.protect_timeout = timedelta(seconds=protect_timeout_s)
        self.orders: dict[str, Order] = store.load() if store else {}
        self.brackets: dict[str, _Bracket] = {}
        self.position = 0
        self.avg_entry = 0.0
        self.trade_pnl = 0.0          # realized gross for the open trade
        self.trade_fees = 0.0
        self.closed_trades: list[dict] = []
        self.events_log: list[str] = []
        self._now: datetime | None = None          # processing clock (vs event timestamps)
        if any(not o.is_terminal for o in self.orders.values()):
            self.risk.set_execution_uncertain(True, "restart with non-terminal orders: reconcile required")

    # ---------------------------------------------------------------- utils
    def _log(self, ts: datetime, cl: str | None, msg: str) -> None:
        self.events_log.append(f"{ts.isoformat()} {cl or '-'} {msg}")
        log.info("%s %s", cl, msg)
        if self.store:
            self.store.journal(ts, cl, msg)

    def _persist(self, o: Order) -> None:
        if self.store:
            self.store.save(o)

    def _send(self, o: Order, now: datetime) -> None:
        self.orders[o.cl_ord_id] = o
        o.submitted_at = now
        o.transition(S.SUBMITTED, now, "sent")
        self._persist(o)
        try:
            self.broker.submit(o)
            self._log(now, o.cl_ord_id, f"SUBMIT {o.role} {o.type.value} side={o.side} qty={o.qty} px={o.price}")
        except ConnectionError as e:
            o.transition(S.UNKNOWN, now, f"send failed: {e}")
            self.risk.set_execution_uncertain(True, f"send failed for {o.cl_ord_id}")
            self._log(now, o.cl_ord_id, f"UNKNOWN after send failure: {e}")
        self._persist(o)

    def _working(self, roles: tuple[str, ...]) -> list[Order]:
        return [o for o in self.orders.values() if o.role in roles and o.state in OPEN | {S.UNKNOWN}]

    # ---------------------------------------------------------------- entry
    def submit_bracket(self, decision_id: str, direction: int, qty: int, tp_points: float, sl_points: float,
                       intent: TradeIntent, now: datetime) -> Order | None:
        cl = client_order_id(decision_id, "entry")
        if cl in self.orders or (self.store and self.store.has_decision(decision_id)):
            self._log(now, cl, "DUPLICATE decision ignored (idempotency)")
            return self.orders.get(cl)
        if self.risk.state.execution_uncertain:
            self._log(now, cl, "REFUSED: execution state uncertain")
            return None
        if self.position != 0 or self._working(("entry", "exit")):
            self._log(now, cl, "REFUSED: position or working order exists")
            return None
        if not self.broker.connected:
            self._log(now, cl, "REFUSED: broker not connected")
            return None
        o = Order(cl, self.symbol, direction, qty, OrderType.MARKET, role="entry", group=decision_id,
                  decision_id=decision_id)
        self.brackets[decision_id] = _Bracket(decision_id, direction, tp_points, sl_points, intent, cl)
        self._send(o, now)
        return o

    def _protect(self, b: _Bracket, now: datetime) -> None:
        """(Re)place stop + target for the CURRENT position size, attached to the average fill."""
        for cl in b.children:
            ch = self.orders[cl]
            if ch.state in (S.SUBMITTED, S.ACKNOWLEDGED, S.PARTIALLY_FILLED, S.UNKNOWN):
                self._cancel(ch, now, "replace")
        b.gen += 1
        qty = abs(self.position)
        side = -b.direction
        stop_px = self.inst.round_to_tick(self.avg_entry - b.direction * b.sl_points)
        tgt_px = self.inst.round_to_tick(self.avg_entry + b.direction * b.tp_points)
        stop = Order(client_order_id(b.decision_id, f"stop{b.gen}"), self.symbol, side, qty, OrderType.STOP, stop_px,
                     "stop", b.decision_id, b.decision_id)
        tgt = Order(client_order_id(b.decision_id, f"target{b.gen}"), self.symbol, side, qty, OrderType.LIMIT, tgt_px,
                    "target", b.decision_id, b.decision_id)
        b.children += [stop.cl_ord_id, tgt.cl_ord_id]
        self._send(stop, now)
        self._send(tgt, now)
        b.protect_deadline = now + self.protect_timeout

    def _cancel(self, o: Order, now: datetime, why: str) -> None:
        try:
            o.transition(S.CANCEL_PENDING, now, why)
            self.broker.cancel(o.cl_ord_id)
        except ConnectionError:
            o.transition(S.UNKNOWN, now, "cancel send failed")
            self.risk.set_execution_uncertain(True, "cancel failed")
        self._persist(o)

    # ---------------------------------------------------------------- events
    def process_events(self, now: datetime) -> None:
        """Drain the broker queue completely (handling one event can cause new ones, e.g. child acks)."""
        self._now = now
        for _ in range(100):
            evs = self.broker.poll_events()
            if not evs:
                break
            for ev in evs:
                self._on_event(ev, now)
        self.check_timeouts(now)

    def _on_event(self, ev: BrokerEvent, now: datetime) -> None:
        if ev.kind in ("disconnect", "reconnect"):
            self._log(ev.ts or now, None, ev.kind.upper())
            self.risk.set_execution_uncertain(True, f"broker {ev.kind}: reconcile required")
            return
        o = self.orders.get(ev.cl_ord_id or "")
        if o is None:
            self._log(ev.ts or now, ev.cl_ord_id, f"event for UNKNOWN order: {ev.kind}")
            self.risk.set_execution_uncertain(True, "event for an order we did not send")
            return
        ts = ev.ts or now
        try:
            if ev.kind == "ack":
                if o.state in (S.SUBMITTED, S.UNKNOWN):
                    o.broker_id = ev.broker_id
                    o.transition(S.ACKNOWLEDGED, ts, "ack")
            elif ev.kind == "reject":
                o.reject_reason = ev.reason
                o.transition(S.REJECTED, ts, ev.reason)
                if o.role == "stop" and self.position != 0:
                    self.emergency_flatten(ts, f"protective stop rejected: {ev.reason}")
            elif ev.kind == "cancelled":
                if not o.is_terminal:
                    o.transition(S.CANCELLED, ts, ev.reason or "cancelled")
            elif ev.kind == "fill" and ev.fill is not None:
                if o.state is S.SUBMITTED:
                    o.transition(S.ACKNOWLEDGED, ts, "implicit ack by fill")
                if o.apply_fill(ev.fill):
                    self._on_fill(o, ev.fill, ts)
        except IllegalTransition as e:
            self._log(ts, o.cl_ord_id, f"ILLEGAL TRANSITION: {e}")
            self.risk.set_execution_uncertain(True, str(e))
        self._persist(o)
        self._log(ts, o.cl_ord_id, f"{ev.kind} -> {o.state.value}")

    def _on_fill(self, o: Order, f: Fill, ts: datetime) -> None:
        pv = self.inst.point_value
        fee = f.qty * (self.costs.commission_per_side + self.costs.exchange_fee_per_side)
        self.trade_fees += fee
        signed = o.side * f.qty
        if self.position == 0 or (self.position > 0) == (signed > 0):
            self.avg_entry = (self.avg_entry * abs(self.position) + f.price * f.qty) / (abs(self.position) + f.qty)
            self.position += signed
        else:
            closed = min(abs(signed), abs(self.position))
            self.trade_pnl += (f.price - self.avg_entry) * (1 if self.position > 0 else -1) * closed * pv
            self.position += signed
        self.risk.update_position(1 if self.position else 0, abs(self.position))
        b = self.brackets.get(o.group or "")
        if o.role == "entry" and b is not None:
            actual_rpc = (b.sl_points * pv + self.costs.stop_slippage_ticks * self.inst.tick_size * pv
                          + 2 * (self.costs.commission_per_side + self.costs.exchange_fee_per_side))
            alerts = self.risk.on_fill(b.intent, o.filled_qty, actual_rpc)
            for a in alerts:
                self._log(ts, o.cl_ord_id, "POST-FILL ALERT: " + a)
            self._protect(b, max(ts, self._now or ts))
        if self.position == 0:
            net = self.trade_pnl - self.trade_fees
            self.risk.record_closed_trade(net, ts)
            self.closed_trades.append({"ts": ts.isoformat(), "group": o.group, "exit_role": o.role,
                                       "gross_usd": self.trade_pnl, "fees_usd": self.trade_fees, "net_usd": net})
            self._log(ts, o.cl_ord_id, f"TRADE CLOSED net={net:.2f}")
            self.trade_pnl = self.trade_fees = 0.0
            self.avg_entry = 0.0
            for w in self._working(("stop", "target", "entry")):
                if w.state is not S.UNKNOWN:
                    self._cancel(w, ts, "position flat")
            if b is not None:
                b.protect_deadline = None

    # ---------------------------------------------------------------- timeouts & protection
    def check_timeouts(self, now: datetime) -> None:
        for o in self.orders.values():
            if o.state is S.SUBMITTED and o.submitted_at and now - o.submitted_at > self.ack_timeout:
                o.transition(S.UNKNOWN, now, "ack timeout")
                self._persist(o)
                self.risk.set_execution_uncertain(True, f"no ack for {o.cl_ord_id}")
                self._log(now, o.cl_ord_id, "UNKNOWN: ack timeout")
        if self.position == 0:
            return
        covered = sum(o.remaining for o in self.orders.values()
                      if o.role == "stop" and o.state in (S.ACKNOWLEDGED, S.PARTIALLY_FILLED))
        if covered >= abs(self.position):
            for b in self.brackets.values():
                b.protect_deadline = None
            return
        for b in self.brackets.values():
            if b.protect_deadline and now >= b.protect_deadline:
                if not b.stop_resent:
                    b.stop_resent = True
                    self._log(now, None, "UNPROTECTED: re-sending stop once")
                    self._protect(b, now)
                else:
                    self.emergency_flatten(now, "position unprotected after stop re-send")

    # ---------------------------------------------------------------- flatten
    def flatten(self, now: datetime, reason: str) -> None:
        for w in self._working(("stop", "target", "entry")):
            if w.state is not S.UNKNOWN and w.state is not S.CANCEL_PENDING:
                self._cancel(w, now, "flatten")
        bpos = sum(p.qty for p in self.broker.positions() if p.symbol == self.symbol) if self.broker.connected \
            else self.position
        if bpos != 0 and not self._working(("exit",)):
            o = Order(client_order_id(f"flatten-{now.isoformat()}", "exit"), self.symbol, -1 if bpos > 0 else 1,
                      abs(bpos), OrderType.MARKET, role="exit", group=next(iter(self.brackets), None))
            self._send(o, now)
        self._log(now, None, f"FLATTEN: {reason}")

    def emergency_flatten(self, now: datetime, reason: str) -> None:
        self._log(now, None, f"EMERGENCY FLATTEN: {reason}")
        self.risk.engage_kill_switch(f"emergency flatten: {reason}")
        self.flatten(now, reason)

    # ---------------------------------------------------------------- reconciliation
    def reconcile(self, now: datetime) -> list[str]:
        """Resolve UNKNOWN orders from broker status and compare positions. Returns mismatches."""
        if not self.broker.connected:
            return ["broker not connected"]
        issues = []
        for o in list(self.orders.values()):
            if o.state is not S.UNKNOWN and o.state is not S.CANCEL_PENDING:
                continue
            st = self.broker.order_status(o.cl_ord_id)
            if st is None:
                if o.state is S.UNKNOWN:
                    o.transition(S.REJECTED, now, "not found at broker after timeout")   # never reached the broker
                    self._log(now, o.cl_ord_id, "RECONCILE: order never reached broker")
                continue
            if st.filled_qty > o.filled_qty:          # we missed fill events: book the difference
                missed = st.filled_qty - o.filled_qty
                px = st.avg_fill_price if o.avg_fill_price is None else \
                    (st.avg_fill_price * st.filled_qty - o.avg_fill_price * o.filled_qty) / missed
                f = Fill(f"recon-{o.cl_ord_id}-{st.filled_qty}", o.cl_ord_id, missed, px, now)
                if o.apply_fill(f):
                    self._on_fill(o, f, now)
            if st.state in (S.ACKNOWLEDGED,) and o.state in (S.UNKNOWN,):
                o.transition(S.ACKNOWLEDGED, now, "reconciled")
            elif st.state in (S.CANCELLED, S.REJECTED) and not o.is_terminal:
                o.transition(st.state, now, "reconciled")
            self._persist(o)
        bpos = sum(p.qty for p in self.broker.positions() if p.symbol == self.symbol)
        if bpos != self.position:
            issues.append(f"position mismatch: broker {bpos} vs internal {self.position}")
        if bpos != 0:
            covered = sum(s.qty - s.filled_qty for s in self.broker.open_orders() if s.role == "stop")
            if covered < abs(bpos):
                issues.append(f"broker position {bpos} not fully protected (stop qty {covered})")
        if any(o.state is S.UNKNOWN for o in self.orders.values()):
            issues.append("orders still UNKNOWN")
        if issues:
            for i in issues:
                self._log(now, None, "RECONCILE MISMATCH: " + i)
            self.risk.set_execution_uncertain(True, "; ".join(issues))
            if any("not fully protected" in i for i in issues):
                self.emergency_flatten(now, issues[-1])
        else:
            self.risk.mark_account_synced(self.broker.account_equity(), 1 if bpos else 0, abs(bpos))
            self.risk.set_execution_uncertain(False)
            self._log(now, None, "RECONCILED OK")
        return issues
