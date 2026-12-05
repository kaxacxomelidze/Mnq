"""Simulated broker for paper trading and tests. It is labeled simulated everywhere
(`is_simulated = True`); nothing it reports is a real fill.

Fill rules (same as the backtester): market orders fill at the next bar's OPEN with adverse
half-spread + slippage; stops trigger on the bar's range and fill at the stop (or the open if
gapped) plus stop slippage; limits need trade-through by `limit_through_ticks`; if a stop and a
target of the same bracket could both fill in one bar, the stop fills (conservative). OCO
siblings are cancelled when one fills. Fault injection: reject_prob, partial_fill_prob,
drop_next_acks (ack lost -> client sees a timeout), disconnect().
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

import numpy as np

from mnq.config import CostConfig
from mnq.execution.broker import Broker, BrokerEvent, BrokerOrderStatus, BrokerPosition
from mnq.execution.orders import Fill, Order, OrderState, OrderType
from mnq.instrument import MNQ, Instrument


@dataclass
class _SO:
    cl: str
    side: int
    qty: int
    type: OrderType
    price: float | None
    role: str
    group: str | None
    state: OrderState = OrderState.ACKNOWLEDGED
    filled: int = 0
    avg: float | None = None


class SimBroker(Broker):
    name = "SimBroker"
    is_simulated = True

    def __init__(self, costs: CostConfig = CostConfig(), instrument: Instrument = MNQ, start_equity: float = 10_000.0,
                 reject_prob: float = 0.0, partial_fill_prob: float = 0.0, seed: int = 0, symbol: str = "MNQ"):
        self.costs, self.inst, self.symbol = costs, instrument, symbol
        self.reject_prob, self.partial_fill_prob = reject_prob, partial_fill_prob
        self.rng = np.random.default_rng(seed)
        self._orders: dict[str, _SO] = {}
        self._events: list[BrokerEvent] = []
        self._connected = False
        self.drop_next_acks = 0
        self.pos = 0
        self.avg = 0.0
        self.cash = start_equity
        self.last_price: float | None = None
        self._fill_seq = 0
        self.now: datetime | None = None

    # ---------------------------------------------------------------- Broker API
    def connect(self) -> None:
        was = self._connected
        self._connected = True
        if not was and self.now is not None:
            self._events.append(BrokerEvent("reconnect", None, self.now))

    def disconnect(self) -> None:
        self._connected = False

    @property
    def connected(self) -> bool:
        return self._connected

    def submit(self, order: Order) -> None:
        if not self._connected:
            raise ConnectionError("SimBroker disconnected")
        if order.cl_ord_id in self._orders:
            return                                         # idempotent
        now = self.now or order.submitted_at
        if self.rng.random() < self.reject_prob:
            self._orders[order.cl_ord_id] = _SO(order.cl_ord_id, order.side, order.qty, order.type, order.price,
                                                order.role, order.group, OrderState.REJECTED)
            self._events.append(BrokerEvent("reject", order.cl_ord_id, now, reason="sim reject"))
            return
        self._orders[order.cl_ord_id] = _SO(order.cl_ord_id, order.side, order.qty, order.type, order.price,
                                            order.role, order.group)
        if self.drop_next_acks > 0:
            self.drop_next_acks -= 1                       # accepted, but the ack never arrives
            return
        self._events.append(BrokerEvent("ack", order.cl_ord_id, now, broker_id=f"sim-{len(self._orders)}"))

    def cancel(self, cl_ord_id: str) -> None:
        if not self._connected:
            raise ConnectionError("SimBroker disconnected")
        o = self._orders.get(cl_ord_id)
        if o and o.state in (OrderState.ACKNOWLEDGED, OrderState.PARTIALLY_FILLED):
            o.state = OrderState.CANCELLED
            self._events.append(BrokerEvent("cancelled", cl_ord_id, self.now))

    def poll_events(self) -> list[BrokerEvent]:
        if not self._connected:
            return []
        ev, self._events = self._events, []
        return ev

    def positions(self) -> list[BrokerPosition]:
        return [BrokerPosition(self.symbol, self.pos, self.avg)] if self.pos else []

    def order_status(self, cl_ord_id: str) -> BrokerOrderStatus | None:
        o = self._orders.get(cl_ord_id)
        return None if o is None else BrokerOrderStatus(o.cl, o.state, o.filled, o.avg, o.role, o.qty)

    def open_orders(self) -> list[BrokerOrderStatus]:
        return [BrokerOrderStatus(o.cl, o.state, o.filled, o.avg, o.role, o.qty) for o in self._orders.values()
                if o.state in (OrderState.ACKNOWLEDGED, OrderState.PARTIALLY_FILLED)]

    def account_equity(self) -> float:
        unreal = (self.last_price - self.avg) * self.pos * self.inst.point_value if self.pos and self.last_price else 0.0
        return self.cash + unreal

    # ---------------------------------------------------------------- simulation
    def _fill(self, o: _SO, qty: int, px: float, ts: datetime) -> None:
        pv = self.inst.point_value
        q = o.side * qty
        if self.pos == 0 or np.sign(self.pos) == np.sign(q):          # open / add
            self.avg = (self.avg * abs(self.pos) + px * qty) / (abs(self.pos) + qty)
        else:                                                            # reduce / close
            closed = min(qty, abs(self.pos))
            self.cash += (px - self.avg) * np.sign(self.pos) * closed * pv
            if qty > closed:
                self.avg = px
        self.pos += q
        if self.pos == 0:
            self.avg = 0.0
        self.cash -= qty * (self.costs.commission_per_side + self.costs.exchange_fee_per_side)
        o.avg = px if o.avg is None else (o.avg * o.filled + px * qty) / (o.filled + qty)
        o.filled += qty
        o.state = OrderState.FILLED if o.filled == o.qty else OrderState.PARTIALLY_FILLED
        self._fill_seq += 1
        self._events.append(BrokerEvent("fill", o.cl, ts, fill=Fill(f"simfill-{self._fill_seq}", o.cl, qty, px, ts)))
        if o.state is OrderState.FILLED and o.group and o.role in ("stop", "target"):
            for s in self._orders.values():                              # OCO
                if s.group == o.group and s.cl != o.cl and s.role in ("stop", "target") and \
                        s.state in (OrderState.ACKNOWLEDGED, OrderState.PARTIALLY_FILLED):
                    s.state = OrderState.CANCELLED
                    self._events.append(BrokerEvent("cancelled", s.cl, ts, reason="OCO"))

    def on_bar(self, ts_open: datetime, ts_close: datetime, o: float, h: float, l: float, c: float) -> None:
        """Process one completed bar: market orders at the open, then stops (first), then limits."""
        tick = self.inst.tick_size
        cc = self.costs
        self.now = ts_open
        live = lambda: [x for x in self._orders.values()
                        if x.state in (OrderState.ACKNOWLEDGED, OrderState.PARTIALLY_FILLED)]
        for x in live():
            if x.type is OrderType.MARKET and x.state in (OrderState.ACKNOWLEDGED, OrderState.PARTIALLY_FILLED):
                qty = x.qty - x.filled
                if qty > 1 and self.rng.random() < self.partial_fill_prob:
                    qty = int(self.rng.integers(1, qty))
                self._fill(x, qty, o + x.side * (cc.half_spread_ticks + cc.entry_slippage_ticks) * tick, ts_open)
        self.now = ts_close
        alive = lambda x: x.state in (OrderState.ACKNOWLEDGED, OrderState.PARTIALLY_FILLED)
        for x in live():
            if x.type is OrderType.STOP and alive(x):
                trig = (h >= x.price) if x.side == 1 else (l <= x.price)
                if trig:
                    gap = (o >= x.price) if x.side == 1 else (o <= x.price)
                    base = o if gap else x.price
                    self._fill(x, x.qty - x.filled, base + x.side * cc.stop_slippage_ticks * tick, ts_close)
        for x in live():
            if x.type is OrderType.LIMIT and alive(x):
                thr = cc.limit_through_ticks * tick
                hit = (l <= x.price - thr) if x.side == 1 else (h >= x.price + thr)
                if hit:
                    self._fill(x, x.qty - x.filled, x.price, ts_close)
        self.last_price = c
