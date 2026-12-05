"""Broker interface (same contract for SimBroker and real adapters). Synchronous by design:
the runtime loop polls; a real adapter runs its websocket in a thread and queues events."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime

from mnq.execution.orders import Fill, Order, OrderState


@dataclass(frozen=True)
class BrokerEvent:
    kind: str                       # ack | reject | fill | cancelled | disconnect | reconnect
    cl_ord_id: str | None
    ts: datetime
    broker_id: str | None = None
    fill: Fill | None = None
    reason: str = ""


@dataclass(frozen=True)
class BrokerPosition:
    symbol: str
    qty: int                        # signed
    avg_price: float


@dataclass(frozen=True)
class BrokerOrderStatus:
    cl_ord_id: str
    state: OrderState
    filled_qty: int
    avg_fill_price: float | None
    role: str = ""
    qty: int = 0


class Broker(ABC):
    name: str = "abstract"
    is_simulated: bool = True

    @abstractmethod
    def connect(self) -> None: ...

    @property
    @abstractmethod
    def connected(self) -> bool: ...

    @abstractmethod
    def submit(self, order: Order) -> None:
        """Send one order. Must be idempotent on cl_ord_id (a resend of a known id is ignored)."""

    @abstractmethod
    def cancel(self, cl_ord_id: str) -> None: ...

    @abstractmethod
    def poll_events(self) -> list[BrokerEvent]: ...

    @abstractmethod
    def positions(self) -> list[BrokerPosition]: ...

    @abstractmethod
    def order_status(self, cl_ord_id: str) -> BrokerOrderStatus | None: ...

    @abstractmethod
    def open_orders(self) -> list[BrokerOrderStatus]: ...

    @abstractmethod
    def account_equity(self) -> float: ...
