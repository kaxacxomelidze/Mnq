"""Futures decision engine (MNQ). See docs/ARCHITECTURE.md §2, §5, MATH_SPEC.md, AUDIT.md.

Pipeline per bar close:
  shared FeaturePipeline (ATR, EWMA vol, vol percentile, regime)  [same code as research]
  -> if in position: CLOSE_POSITION only on risk/session/regime grounds, else hold
  -> data quality / UNSTABLE / event blackout -> NO_TRADE
  -> each candidate (direction x bracket) in the current (regime, vol, session) context:
     edge-store estimate at Bonferroni alpha
  -> eligible only if EV state is EVIDENCED_POSITIVE (n_eff >= min, EV_lo > min edge)
  -> fractional Kelly at the lower bound of p -> RiskManager verdict (absolute authority)
Every return value carries the reasons, EV breakdown and provenance.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime, timedelta
from enum import Enum

import numpy as np
import pandas as pd

from mnq.config import Settings
from mnq.events import EventCalendar
from mnq.features import BAR_1M, FeatureParams, Features, feature_arrays, snapshot
from mnq.instrument import MNQ, Instrument
from mnq.quant.kelly import size_position
from mnq.quant.probability import prob_tp_before_sl
from mnq.quant.regime import Regime
from mnq.research.edge_store import EdgeStore, EVState, SetupEstimate, SetupKey
from mnq.research.labeling import bracket_points
from mnq.risk.manager import RiskManager, TradeIntent
from mnq.session import session_bucket


class Action(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    NO_TRADE = "NO_TRADE"
    CLOSE_POSITION = "CLOSE_POSITION"


@dataclass(frozen=True)
class EngineParams:
    features: FeatureParams = FeatureParams()
    brackets: tuple[tuple[float, float], ...] = ((1.0, 1.0), (1.5, 1.0), (2.0, 1.0), (1.0, 1.5))
    horizon: int = 30
    flatten_on_unstable: bool = True
    condition_on_session: bool = True
    require_event_calendar: bool = False    # True in paper/live (set by the runtime builder)

    @property
    def min_bars(self) -> int:
        return self.features.min_bars


@dataclass
class Decision:
    ts: datetime
    action: Action
    contracts: int = 0
    tp_points: float | None = None
    sl_points: float | None = None
    setup_key: str | None = None
    p_long: float | None = None
    p_short: float | None = None
    ev_usd: float | None = None
    ev_lo_usd: float | None = None
    confidence: float | None = None          # posterior P(p > breakeven) of chosen setup
    reasons: list[str] = field(default_factory=list)
    metrics: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ts"] = self.ts.isoformat()
        d["action"] = self.action.value
        return d


class LookAheadError(RuntimeError):
    pass


@dataclass(frozen=True)
class Bars:
    """Trailing OHLC window. `ts` is the DECISION time = close of the last bar.

    Use Bars.from_frame(df) with a DataFrame indexed by bar OPEN time (UTC); it sets
    ts = last_open + bar_length and verifies that no bar ends after ts (audit D-01).
    """
    ts: datetime
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray
    last_bar_open: datetime | None = None
    bar_length: timedelta = BAR_1M

    def __post_init__(self):
        if self.ts.tzinfo is None:
            raise ValueError("Bars.ts must be timezone-aware")
        if self.last_bar_open is not None and self.last_bar_open + self.bar_length > self.ts:
            raise LookAheadError(f"bar opened {self.last_bar_open} is not complete at decision time {self.ts}")

    @classmethod
    def from_frame(cls, df: pd.DataFrame, bar_length: timedelta = BAR_1M,
                   decision_ts: datetime | None = None) -> "Bars":
        idx = df.index
        if idx.tz is None:
            raise ValueError("bar index must be timezone-aware (UTC)")
        if not idx.is_monotonic_increasing or idx.has_duplicates:
            raise ValueError("bar index must be strictly increasing")
        last_open = idx[-1].to_pydatetime()
        ts = decision_ts or (last_open + bar_length)
        return cls(ts, df["open"].to_numpy(float), df["high"].to_numpy(float), df["low"].to_numpy(float),
                   df["close"].to_numpy(float), last_open, bar_length)


def compute_features(bars: Bars, p: EngineParams, stale: bool = False) -> Features | None:
    c = np.asarray(bars.close, dtype=float)
    if c.size < p.min_bars:
        return None
    fa = feature_arrays(bars.high, bars.low, c, p.features)
    return snapshot(bars.ts, c, fa, c.size - 1, p.features, stale)


class DecisionEngine:
    def __init__(self, settings: Settings, edge_store: EdgeStore, risk: RiskManager,
                 params: EngineParams = EngineParams(), instrument: Instrument = MNQ,
                 events: EventCalendar | None = None):
        self.s = settings
        self.edges = edge_store
        self.risk = risk
        self.p = params
        self.inst = instrument
        self.events = events

    def decide(self, bars: Bars, position_qty: int = 0, data_stale: bool = False,
               features: Features | None = None) -> Decision:
        """`features` may be supplied by a caller that computed them with the SAME shared pipeline
        (the backtester does this for speed; parity is tested). Its ts must equal bars.ts."""
        now = bars.ts
        self.risk.set_data_stale(data_stale)
        if features is not None and features.ts != now:
            raise LookAheadError(f"features ts {features.ts} != decision ts {now}")
        feats = features if features is not None else compute_features(bars, self.p, stale=data_stale)
        if feats is None:
            return Decision(now, Action.NO_TRADE, reasons=[f"warm-up: need {self.p.min_bars} bars"])
        session = session_bucket(now) if self.p.condition_on_session else "ALL"
        metrics: dict = {"features": feats.to_dict(), "session": session, "risk": self.risk.snapshot(),
                         "model_version": self.edges.model_version}

        # ---- in position: exits are owned by the bracket; engine only forces flat
        if position_qty != 0:
            flat, why = self.risk.flatten_required(now)
            if flat:
                return Decision(now, Action.CLOSE_POSITION, reasons=[why], metrics=metrics)
            if self.p.flatten_on_unstable and feats.regime.regime is Regime.UNSTABLE:
                return Decision(now, Action.CLOSE_POSITION,
                                reasons=["regime UNSTABLE: " + "; ".join(feats.regime.reasons)], metrics=metrics)
            return Decision(now, Action.NO_TRADE, reasons=["holding: protective bracket active"], metrics=metrics)

        if feats.regime.regime is Regime.UNSTABLE:
            return Decision(now, Action.NO_TRADE,
                            reasons=["regime UNSTABLE: " + "; ".join(feats.regime.reasons)], metrics=metrics)
        if not feats.regime.data_ok:
            return Decision(now, Action.NO_TRADE,
                            reasons=["insufficient data: " + "; ".join(feats.regime.reasons)], metrics=metrics)
        if not (feats.atr > 0 and math.isfinite(feats.atr)):
            return Decision(now, Action.NO_TRADE, reasons=["invalid ATR"], metrics=metrics)
        if self.events is not None:
            blocked, why = self.events.check(now)
            if blocked:
                return Decision(now, Action.NO_TRADE, reasons=[why], metrics=metrics)
        elif self.p.require_event_calendar:
            return Decision(now, Action.NO_TRADE, reasons=["no economic-event calendar loaded"], metrics=metrics)

        # ---- evaluate every candidate setup in the current context
        alpha = self.edges.alpha_effective()
        cands: list[tuple[int, SetupEstimate, float, float]] = []
        for direction in (1, -1):
            for tp_m, sl_m in self.p.brackets:
                key = SetupKey(direction, feats.regime.regime.value, feats.vol_bucket.value, session, tp_m, sl_m)
                tp_pts, sl_pts = bracket_points(feats.atr, tp_m, sl_m, self.inst)
                cands.append((direction, self.edges.estimate(key, tp_pts, sl_pts, alpha, feats.atr), tp_pts, sl_pts))

        best_by_dir = {d: max((c for c in cands if c[0] == d), key=lambda c: c[1].p_win - c[1].breakeven_p)
                       for d in (1, -1)}
        p_long, p_short = best_by_dir[1][1].p_win, best_by_dir[-1][1].p_win
        metrics["alpha_effective"] = alpha
        metrics["baseline_p_driftless"] = {f"tp{t:g}/sl{s:g}": prob_tp_before_sl(t, s, 0.0, 1.0)
                                          for t, s in self.p.brackets}
        metrics["candidates"] = [c[1].to_dict() for c in cands]

        eligible = [c for c in cands if c[1].ev_state == EVState.EVIDENCED]
        if not eligible:
            best = max(cands, key=lambda c: c[1].ev_lo_usd)
            states = {s: sum(1 for c in cands if c[1].ev_state == s)
                      for s in (EVState.NEGATIVE, EVState.UNCERTAIN, EVState.EVIDENCED)}
            reason = (f"no setup with evidenced edge (n_eff >= {self.s.stats.min_samples} and "
                      f"EV_lo > ${self.s.stats.min_edge_usd:.2f}); states={states}; best EV_lo="
                      f"${best[1].ev_lo_usd:.2f} for {best[1].key} (n={best[1].n}, n_eff={best[1].n_eff:.0f})")
            return Decision(now, Action.NO_TRADE, p_long=p_long, p_short=p_short, setup_key=best[1].key,
                            ev_usd=best[1].ev_usd, ev_lo_usd=best[1].ev_lo_usd, reasons=[reason], metrics=metrics)

        direction, est, tp_pts, sl_pts = max(eligible, key=lambda c: c[1].ev_lo_usd)
        rc = self.s.risk
        sizing = size_position(est.p_win_lo, est.net_win_usd, est.net_loss_usd, self.risk.current_equity,
                               rc.kelly_fraction, rc.max_risk_per_trade, rc.max_contracts,
                               self.risk.remaining_daily_loss)
        metrics["sizing"] = sizing.to_dict()
        metrics["ev_breakdown"] = est.breakdown
        metrics["provenance"] = {k: getattr(est, k) for k in
                                 ("model_version", "n", "n_eff", "n_eff_autocorr", "data_start", "data_end",
                                  "p_win_ci", "ambiguous_pct", "alpha_used")}
        base = dict(p_long=p_long, p_short=p_short, ev_usd=est.ev_usd, ev_lo_usd=est.ev_lo_usd,
                    confidence=est.prob_p_above_breakeven, setup_key=est.key,
                    tp_points=tp_pts, sl_points=sl_pts, metrics=metrics)
        if sizing.contracts == 0:
            if sizing.limited_by == "max_risk_per_trade":
                why0 = (f"1 contract risks ${est.net_loss_usd:.2f} > max risk per trade ${rc.max_risk_per_trade:.2f} "
                        f"(stop {sl_pts:g} pts at current ATR)")
            elif sizing.limited_by == "remaining_daily_loss":
                why0 = f"1 contract risks ${est.net_loss_usd:.2f} > remaining daily loss ${self.risk.remaining_daily_loss:.2f}"
            else:
                why0 = f"edge too small for 1 contract: Kelly f*={sizing.kelly_full:.4f}, limited by {sizing.limited_by}"
            return Decision(now, Action.NO_TRADE, reasons=[why0], **base)
        verdict = self.risk.evaluate(TradeIntent(direction, sizing.contracts, est.net_loss_usd), now)
        metrics["risk_verdict"] = verdict.to_dict()
        if not verdict.approved:
            return Decision(now, Action.NO_TRADE, reasons=["edge found but risk veto: " + "; ".join(verdict.reasons)],
                            **base)
        metrics["ev_breakdown"] = {**est.breakdown, "contracts": verdict.contracts,
                                   "ev_total_usd": est.ev_usd * verdict.contracts}
        why = (f"{est.key}: p={est.p_win:.3f} (lo {est.p_win_lo:.3f}) vs breakeven {est.breakeven_p:.3f}, "
               f"EV=${est.ev_usd:.2f} EV_lo=${est.ev_lo_usd:.2f}/contract, n={est.n} n_eff={est.n_eff:.0f}, "
               f"alpha={alpha:.5f}, ambiguous={est.ambiguous_pct:.1%}")
        return Decision(now, Action.LONG if direction == 1 else Action.SHORT, contracts=verdict.contracts,
                        reasons=[why, *verdict.reasons], **base)
