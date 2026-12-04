"""Triple-barrier outcome labeling (audit F-01, F-02, F-10).

Decision at the CLOSE of bar t, entry at the OPEN of bar t+1, ATR measured at t.
Labels: +1 = TP first, -1 = SL first, 0 = time-out (exit at close of bar t+horizon).

Execution realism:
- TP is a resting LIMIT: it counts as filled only if price trades THROUGH it by
  `limit_through_ticks` (a touch is not a fill; queue position unknown).
- If one bar trades through TP and also hits SL, the order inside the bar is unknown.
  With tick data for that bar the true first event is used; otherwise the outcome is the
  conservative SL and the label is flagged `ambiguous` so its frequency can be reported.
- A stop gapped through at a bar's open fills at that open (worse than the stop).
- MAE (max adverse excursion, points) and bars held are recorded for every event.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np

from mnq.instrument import MNQ, Instrument


@dataclass(frozen=True)
class Event:
    label: int
    exit_points: float          # gross P/L in points per contract (direction-adjusted)
    bars_held: int
    ambiguous: bool
    resolved_by_ticks: bool
    mae_points: float
    tp_points: float
    sl_points: float


def bracket_points(atr_value: float, tp_mult: float, sl_mult: float,
                   instrument: Instrument = MNQ) -> tuple[float, float]:
    tick = instrument.tick_size
    return (max(tick, instrument.ceil_to_tick(tp_mult * atr_value)),
            max(tick, instrument.ceil_to_tick(sl_mult * atr_value)))


def first_touch_from_ticks(prices: np.ndarray, direction: int, tp_level: float, sl_level: float) -> int:
    """Return +1 if TP level is traded through first, -1 if SL first, 0 if neither (by trade order)."""
    for px in np.asarray(prices, dtype=float):
        if direction == 1:
            if px <= sl_level:
                return -1
            if px >= tp_level:
                return 1
        else:
            if px >= sl_level:
                return -1
            if px <= tp_level:
                return 1
    return 0


def label_event(o, h, l, c, t: int, direction: int, tp_points: float, sl_points: float, horizon: int,
                instrument: Instrument = MNQ, limit_through_ticks: float = 1.0,
                tick_prices: Mapping[int, np.ndarray] | None = None) -> Event | None:
    """Label one trade decided at the close of bar t. None if the future window is incomplete."""
    if direction not in (1, -1):
        raise ValueError("direction must be +1 or -1")
    n = len(o)
    end = t + horizon
    if t + 1 >= n or end >= n:
        return None                         # never label with a partial future
    entry = o[t + 1]
    through = limit_through_ticks * instrument.tick_size
    if direction == 1:
        tp_lvl, sl_lvl = entry + tp_points + through, entry - sl_points
    else:
        tp_lvl, sl_lvl = entry - tp_points - through, entry + sl_points
    mae = 0.0

    def sl_exit(k: int) -> float:
        # a bar that OPENS beyond the stop (gap) fills at the open, not at the stop price
        gap = (o[k] < sl_lvl) if direction == 1 else (o[k] > sl_lvl)
        return direction * (o[k] - entry) if gap else -sl_points

    for k in range(t + 1, end + 1):
        adverse = (entry - l[k]) if direction == 1 else (h[k] - entry)
        mae = max(mae, adverse)
        hit_tp = h[k] >= tp_lvl if direction == 1 else l[k] <= tp_lvl
        hit_sl = l[k] <= sl_lvl if direction == 1 else h[k] >= sl_lvl
        if hit_tp and hit_sl:
            if tick_prices is not None and k in tick_prices:
                first = first_touch_from_ticks(tick_prices[k], direction, tp_lvl, sl_lvl)
                if first == 1:
                    return Event(1, tp_points, k - t, False, True, mae, tp_points, sl_points)
                return Event(-1, sl_exit(k), k - t, False, True, max(mae, sl_points), tp_points, sl_points)
            return Event(-1, sl_exit(k), k - t, True, False, max(mae, sl_points), tp_points, sl_points)
        if hit_sl:
            return Event(-1, sl_exit(k), k - t, False, False, max(mae, sl_points), tp_points, sl_points)
        if hit_tp:
            return Event(1, tp_points, k - t, False, False, mae, tp_points, sl_points)
    return Event(0, direction * (c[end] - entry), horizon, False, False, mae, tp_points, sl_points)


@dataclass(frozen=True)
class Labels:
    label: np.ndarray          # float: +1, -1, 0, NaN (not labelable)
    tp_points: np.ndarray
    sl_points: np.ndarray
    exit_points: np.ndarray
    bars_held: np.ndarray
    ambiguous: np.ndarray      # bool
    mae_points: np.ndarray


def triple_barrier(open_, high, low, close, atr_values, direction: int, tp_mult: float,
                   sl_mult: float, horizon: int, instrument: Instrument = MNQ,
                   limit_through_ticks: float = 1.0,
                   tick_prices: Mapping[int, np.ndarray] | None = None) -> Labels:
    """Label every bar (overlapping; for analysis). Research uses non-overlapping events."""
    if tp_mult <= 0 or sl_mult <= 0 or horizon < 1:
        raise ValueError("tp_mult, sl_mult > 0 and horizon >= 1 required")
    o, h, l, c, a = (np.asarray(x, dtype=float) for x in (open_, high, low, close, atr_values))
    n = o.size
    if not (h.size == l.size == c.size == a.size == n):
        raise ValueError("length mismatch")
    out = {k: np.full(n, np.nan) for k in ("label", "tp", "sl", "exit", "held", "mae")}
    amb = np.zeros(n, dtype=bool)
    for t in range(n - 1):
        if np.isnan(a[t]) or a[t] <= 0:
            continue
        tp_d, sl_d = bracket_points(a[t], tp_mult, sl_mult, instrument)
        ev = label_event(o, h, l, c, t, direction, tp_d, sl_d, horizon, instrument, limit_through_ticks,
                         tick_prices)
        if ev is None:
            break
        out["label"][t], out["tp"][t], out["sl"][t] = ev.label, tp_d, sl_d
        out["exit"][t], out["held"][t], out["mae"][t] = ev.exit_points, ev.bars_held, ev.mae_points
        amb[t] = ev.ambiguous
    return Labels(out["label"], out["tp"], out["sl"], out["exit"], out["held"], amb, out["mae"])
