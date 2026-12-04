"""Triple-barrier outcome labeling. See docs/MATH_SPEC.md §6.

Decision at the CLOSE of bar t, entry at the OPEN of bar t+1, ATR measured at t.
Labels: +1 = TP first, -1 = SL first (or both in the same bar), 0 = timeout.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mnq.instrument import MNQ, Instrument


@dataclass(frozen=True)
class Labels:
    label: np.ndarray          # float: +1, -1, 0, NaN (not labelable)
    tp_points: np.ndarray
    sl_points: np.ndarray
    exit_points: np.ndarray    # gross PnL in points per contract (direction-adjusted)
    bars_held: np.ndarray


def triple_barrier(open_, high, low, close, atr_values, direction: int, tp_mult: float,
                   sl_mult: float, horizon: int, instrument: Instrument = MNQ) -> Labels:
    if direction not in (1, -1):
        raise ValueError("direction must be +1 (long) or -1 (short)")
    if tp_mult <= 0 or sl_mult <= 0 or horizon < 1:
        raise ValueError("tp_mult, sl_mult > 0 and horizon >= 1 required")
    o, h, l, c, a = (np.asarray(x, dtype=float) for x in (open_, high, low, close, atr_values))
    n = o.size
    if not (h.size == l.size == c.size == a.size == n):
        raise ValueError("length mismatch")
    label = np.full(n, np.nan)
    tp_pts = np.full(n, np.nan)
    sl_pts = np.full(n, np.nan)
    exit_pts = np.full(n, np.nan)
    held = np.full(n, np.nan)
    tick = instrument.tick_size

    for t in range(n - 1):
        if np.isnan(a[t]) or a[t] <= 0:
            continue
        end = t + horizon            # last bar index included
        if end >= n:
            break                    # outcome window incomplete: never label with partial future
        entry = o[t + 1]
        tp_d = max(tick, instrument.ceil_to_tick(tp_mult * a[t]))
        sl_d = max(tick, instrument.ceil_to_tick(sl_mult * a[t]))
        hh, ll = h[t + 1:end + 1], l[t + 1:end + 1]
        if direction == 1:
            hit_tp = hh >= entry + tp_d
            hit_sl = ll <= entry - sl_d
        else:
            hit_tp = ll <= entry - tp_d
            hit_sl = hh >= entry + sl_d
        i_tp = int(np.argmax(hit_tp)) if hit_tp.any() else horizon
        i_sl = int(np.argmax(hit_sl)) if hit_sl.any() else horizon
        tp_pts[t], sl_pts[t] = tp_d, sl_d
        if i_sl <= i_tp and i_sl < horizon:          # SL first, or same bar (conservative)
            label[t], exit_pts[t], held[t] = -1, -sl_d, i_sl + 1
        elif i_tp < horizon:
            label[t], exit_pts[t], held[t] = 1, tp_d, i_tp + 1
        else:
            label[t], exit_pts[t], held[t] = 0, direction * (c[end] - entry), horizon
    return Labels(label, tp_pts, sl_pts, exit_pts, held)
