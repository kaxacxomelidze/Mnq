"""MNQ contract specification and price/tick helpers."""
from __future__ import annotations

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class Instrument:
    root: str
    tick_size: float
    tick_value: float

    @property
    def point_value(self) -> float:
        return self.tick_value / self.tick_size

    def round_to_tick(self, price: float) -> float:
        """Nearest tick (ties away from zero)."""
        ticks = math.floor(abs(price) / self.tick_size + 0.5)
        return math.copysign(ticks * self.tick_size, price)

    def floor_to_tick(self, price: float) -> float:
        return math.floor(price / self.tick_size + 1e-9) * self.tick_size

    def ceil_to_tick(self, price: float) -> float:
        return math.ceil(price / self.tick_size - 1e-9) * self.tick_size

    def is_on_grid(self, price: float) -> bool:
        return abs(price / self.tick_size - round(price / self.tick_size)) < 1e-9

    def points_to_usd(self, points: float, contracts: int = 1) -> float:
        return points * self.point_value * contracts

    def ticks_to_points(self, ticks: float) -> float:
        return ticks * self.tick_size


MNQ = Instrument(root="MNQ", tick_size=0.25, tick_value=0.50)
assert MNQ.point_value == 2.0
