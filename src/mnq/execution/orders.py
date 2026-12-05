"""Order model and state machine (audit A-01, spec Phase 12).

States: CREATED -> SUBMITTED -> ACKNOWLEDGED -> PARTIALLY_FILLED -> FILLED
        any open state -> CANCEL_PENDING -> CANCELLED ; SUBMITTED/ACK -> REJECTED
        any non-terminal state -> UNKNOWN (timeout / disconnect) -> resolved by reconciliation
Illegal transitions raise. A fill is applied at most once (fill_id dedupe).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum


class OrderState(str, Enum):
    CREATED = "CREATED"
    SUBMITTED = "SUBMITTED"
    ACKNOWLEDGED = "ACKNOWLEDGED"
    PARTIALLY_FILLED = "PARTIALLY_FILLED"
    FILLED = "FILLED"
    CANCEL_PENDING = "CANCEL_PENDING"
    CANCELLED = "CANCELLED"
    REJECTED = "REJECTED"
    UNKNOWN = "UNKNOWN"


S = OrderState
TERMINAL = {S.FILLED, S.CANCELLED, S.REJECTED}
OPEN = {S.SUBMITTED, S.ACKNOWLEDGED, S.PARTIALLY_FILLED, S.CANCEL_PENDING}
_ALLOWED: dict[OrderState, set[OrderState]] = {
    S.CREATED: {S.SUBMITTED, S.REJECTED, S.CANCELLED},
    S.SUBMITTED: {S.ACKNOWLEDGED, S.REJECTED, S.PARTIALLY_FILLED, S.FILLED, S.CANCEL_PENDING, S.CANCELLED, S.UNKNOWN},
    S.ACKNOWLEDGED: {S.PARTIALLY_FILLED, S.FILLED, S.CANCEL_PENDING, S.CANCELLED, S.REJECTED, S.UNKNOWN},
    S.PARTIALLY_FILLED: {S.PARTIALLY_FILLED, S.FILLED, S.CANCEL_PENDING, S.CANCELLED, S.UNKNOWN},
    S.CANCEL_PENDING: {S.CANCELLED, S.FILLED, S.PARTIALLY_FILLED, S.UNKNOWN},
    S.UNKNOWN: {S.ACKNOWLEDGED, S.PARTIALLY_FILLED, S.FILLED, S.CANCELLED, S.REJECTED, S.CANCEL_PENDING},
    S.FILLED: set(), S.CANCELLED: set(), S.REJECTED: set(),
}


class IllegalTransition(RuntimeError):
    pass


class OrderType(str, Enum):
    MARKET = "MARKET"
    LIMIT = "LIMIT"
    STOP = "STOP"


def client_order_id(decision_id: str, leg: str) -> str:
    """Deterministic id: the same decision can never produce two different orders."""
    return "mnq-" + hashlib.sha256(f"{decision_id}|{leg}".encode()).hexdigest()[:24]


@dataclass(frozen=True)
class Fill:
    fill_id: str
    cl_ord_id: str
    qty: int
    price: float
    ts: datetime


@dataclass
class Order:
    cl_ord_id: str
    symbol: str
    side: int                     # +1 buy, -1 sell
    qty: int
    type: OrderType
    price: float | None = None    # limit or stop price
    role: str = "entry"           # entry | stop | target | exit
    group: str | None = None      # bracket id (OCO siblings share it)
    decision_id: str | None = None
    broker_id: str | None = None
    state: OrderState = OrderState.CREATED
    filled_qty: int = 0
    avg_fill_price: float | None = None
    fill_ids: set = field(default_factory=set)
    history: list = field(default_factory=list)
    submitted_at: datetime | None = None
    reject_reason: str | None = None

    @property
    def remaining(self) -> int:
        return self.qty - self.filled_qty

    @property
    def is_terminal(self) -> bool:
        return self.state in TERMINAL

    def transition(self, new: OrderState, ts: datetime, note: str = "") -> None:
        if new not in _ALLOWED[self.state]:
            raise IllegalTransition(f"{self.cl_ord_id}: {self.state.value} -> {new.value} ({note})")
        self.history.append((ts.isoformat(), self.state.value, new.value, note))
        self.state = new

    def apply_fill(self, f: Fill) -> bool:
        """Returns False for a duplicate fill (ignored). Raises on overfill."""
        if f.fill_id in self.fill_ids:
            return False
        if f.qty <= 0 or self.filled_qty + f.qty > self.qty:
            raise IllegalTransition(f"{self.cl_ord_id}: overfill {self.filled_qty}+{f.qty}>{self.qty}")
        tot = self.filled_qty + f.qty
        self.avg_fill_price = f.price if self.avg_fill_price is None else \
            (self.avg_fill_price * self.filled_qty + f.price * f.qty) / tot
        self.filled_qty = tot
        self.fill_ids.add(f.fill_id)
        self.transition(S.FILLED if tot == self.qty else S.PARTIALLY_FILLED, f.ts, f"fill {f.qty}@{f.price}")
        return True
