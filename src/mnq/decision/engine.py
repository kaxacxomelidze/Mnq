"""Central decision engine. See docs/ARCHITECTURE.md §2, §5 and MATH_SPEC.md.

Pipeline per bar close:
  features (ATR, EWMA vol, vol bucket, regime)
  -> if in position: CLOSE_POSITION only on risk/session/regime grounds, else hold (NO_TRADE)
  -> for each candidate (direction x bracket): edge-store estimate at Bonferroni alpha
  -> keep candidates with n_eff >= min_samples and EV lower bound > 0
  -> Kelly size at the lower bound of p -> risk manager verdict
Every return value carries the reasons and every metric used.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from enum import Enum

import numpy as np

from mnq.config import Settings
from mnq.instrument import MNQ, Instrument
from mnq.quant.kelly import size_position
from mnq.quant.probability import prob_tp_before_sl
from mnq.quant.regime import Regime, RegimeState, classify_regime
from mnq.quant.volatility import (VolBucket, atr, classify_vol, ewma_vol_now, log_returns,
                                  trailing_percentile)
from mnq.research.edge_store import EdgeStore, SetupEstimate, SetupKey
from mnq.risk.manager import RiskManager, TradeIntent


class Action(str, Enum):
    LONG = "LONG"
    SHORT = "SHORT"
    NO_TRADE = "NO_TRADE"
    CLOSE_POSITION = "CLOSE_POSITION"


@dataclass(frozen=True)
class EngineParams:
    atr_period: int = 14
    ewma_lambda: float = 0.94
    vol_rank_window: int = 390          # ~1 RTH session of 1-min bars
    regime_window: int = 120
    vr_q: int = 5
    brackets: tuple[tuple[float, float], ...] = ((1.0, 1.0), (1.5, 1.0), (2.0, 1.0), (1.0, 1.5))
    flatten_on_unstable: bool = True

    @property
    def min_bars(self) -> int:
        return max(self.vol_rank_window, self.regime_window) + self.atr_period + 2


@dataclass(frozen=True)
class Features:
    ts: datetime
    close: float
    atr: float
    ewma_vol: float
    vol_percentile: float
    vol_bucket: VolBucket
    regime: RegimeState

    def to_dict(self) -> dict:
        return {"ts": self.ts.isoformat(), "close": self.close, "atr": self.atr,
                "ewma_vol": self.ewma_vol, "vol_percentile": self.vol_percentile,
                "vol_bucket": self.vol_bucket.value, "regime": self.regime.to_dict()}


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


@dataclass(frozen=True)
class Bars:
    """Trailing OHLC window; last element is the bar that just closed at `ts`."""
    ts: datetime
    open: np.ndarray
    high: np.ndarray
    low: np.ndarray
    close: np.ndarray


def compute_features(bars: Bars, p: EngineParams, stale: bool = False) -> Features | None:
    c = np.asarray(bars.close, dtype=float)
    if c.size < p.min_bars:
        return None
    a = atr(bars.high, bars.low, c, p.atr_period)
    r = log_returns(c)
    ev = ewma_vol_now(r, p.ewma_lambda)
    pct = trailing_percentile(ev, p.vol_rank_window)
    bucket = classify_vol(pct[-1])
    reg = classify_regime(c[-(p.regime_window + 1):], bucket, ev[-(p.regime_window):], q=p.vr_q, stale=stale)
    return Features(bars.ts, float(c[-1]), float(a[-1]), float(ev[-1]), float(pct[-1]), bucket, reg)


class DecisionEngine:
    def __init__(self, settings: Settings, edge_store: EdgeStore, risk: RiskManager,
                 params: EngineParams = EngineParams(), instrument: Instrument = MNQ):
        self.s = settings
        self.edges = edge_store
        self.risk = risk
        self.p = params
        self.inst = instrument

    def _bracket_points(self, atr_value: float, tp_mult: float, sl_mult: float) -> tuple[float, float]:
        tick = self.inst.tick_size
        return (max(tick, self.inst.ceil_to_tick(tp_mult * atr_value)),
                max(tick, self.inst.ceil_to_tick(sl_mult * atr_value)))

    def decide(self, bars: Bars, position_qty: int = 0, data_stale: bool = False) -> Decision:
        now = bars.ts
        self.risk.set_data_stale(data_stale)
        feats = compute_features(bars, self.p, stale=data_stale)
        if feats is None:
            return Decision(now, Action.NO_TRADE, reasons=[f"warm-up: need {self.p.min_bars} bars"])
        metrics: dict = {"features": feats.to_dict(), "risk": self.risk.snapshot()}

        # ---- in position: exits are owned by the bracket; engine only forces flat
        if position_qty != 0:
            flat, why = self.risk.flatten_required(now)
            if flat:
                return Decision(now, Action.CLOSE_POSITION, reasons=[why], metrics=metrics)
            if self.p.flatten_on_unstable and feats.regime.regime is Regime.UNSTABLE:
                return Decision(now, Action.CLOSE_POSITION,
                                reasons=["regime UNSTABLE: " + "; ".join(feats.regime.reasons)], metrics=metrics)
            return Decision(now, Action.NO_TRADE, reasons=["holding: protective bracket active"], metrics=metrics)

        if feats.regime.regime in (Regime.UNSTABLE, Regime.UNKNOWN):
            return Decision(now, Action.NO_TRADE,
                            reasons=[f"regime {feats.regime.regime.value}: " + "; ".join(feats.regime.reasons)],
                            metrics=metrics)
        if not (feats.atr > 0 and math.isfinite(feats.atr)):
            return Decision(now, Action.NO_TRADE, reasons=["invalid ATR"], metrics=metrics)

        # ---- evaluate every candidate setup
        alpha = self.edges.alpha_effective()
        cands: list[tuple[int, SetupEstimate, float, float]] = []
        for direction in (1, -1):
            for tp_m, sl_m in self.p.brackets:
                key = SetupKey(direction, feats.regime.regime.value, feats.vol_bucket.value, tp_m, sl_m)
                tp_pts, sl_pts = self._bracket_points(feats.atr, tp_m, sl_m)
                cands.append((direction, self.edges.estimate(key, tp_pts, sl_pts, alpha), tp_pts, sl_pts))

        best_by_dir = {d: max((c for c in cands if c[0] == d), key=lambda c: c[1].p_win - c[1].breakeven_p)
                       for d in (1, -1)}
        p_long, p_short = best_by_dir[1][1].p_win, best_by_dir[-1][1].p_win
        metrics["alpha_effective"] = alpha
        metrics["baseline_p_driftless"] = {f"tp{t:g}/sl{s:g}": prob_tp_before_sl(t, s, 0.0, 1.0)
                                          for t, s in self.p.brackets}
        metrics["candidates"] = [c[1].to_dict() for c in cands]

        eligible = [c for c in cands if c[1].n_eff >= self.s.stats.min_samples and c[1].ev_lo_usd > 0]
        if not eligible:
            n_max = max(c[1].n_eff for c in cands)
            best = max(cands, key=lambda c: c[1].ev_lo_usd)
            reason = (f"no setup with n_eff >= {self.s.stats.min_samples} and EV lower bound > 0 "
                      f"(max n_eff={n_max:.0f}; best EV_lo=${best[1].ev_lo_usd:.2f} for {best[1].key})")
            return Decision(now, Action.NO_TRADE, p_long=p_long, p_short=p_short,
                            ev_usd=best[1].ev_usd, ev_lo_usd=best[1].ev_lo_usd, reasons=[reason], metrics=metrics)

        direction, est, tp_pts, sl_pts = max(eligible, key=lambda c: c[1].ev_lo_usd)
        rc = self.s.risk
        sizing = size_position(est.p_win_lo, est.net_win_usd, est.net_loss_usd, self.risk.current_equity,
                               rc.kelly_fraction, rc.max_risk_per_trade, rc.max_contracts,
                               self.risk.remaining_daily_loss)
        metrics["sizing"] = sizing.to_dict()
        if sizing.contracts == 0:
            return Decision(now, Action.NO_TRADE, p_long=p_long, p_short=p_short, ev_usd=est.ev_usd,
                            ev_lo_usd=est.ev_lo_usd, confidence=est.prob_p_above_breakeven, setup_key=est.key,
                            reasons=[f"edge too small for 1 contract: Kelly f*={sizing.kelly_full:.4f}, "
                                     f"limited by {sizing.limited_by}"], metrics=metrics)
        verdict = self.risk.evaluate(TradeIntent(direction, sizing.contracts, est.net_loss_usd), now)
        metrics["risk_verdict"] = verdict.to_dict()
        base = dict(p_long=p_long, p_short=p_short, ev_usd=est.ev_usd, ev_lo_usd=est.ev_lo_usd,
                    confidence=est.prob_p_above_breakeven, setup_key=est.key,
                    tp_points=tp_pts, sl_points=sl_pts, metrics=metrics)
        if not verdict.approved:
            return Decision(now, Action.NO_TRADE, reasons=["edge found but risk veto: " + "; ".join(verdict.reasons)],
                            **base)
        why = (f"{est.key}: p={est.p_win:.3f} (lo {est.p_win_lo:.3f}) vs breakeven {est.breakeven_p:.3f}, "
               f"EV=${est.ev_usd:.2f} EV_lo=${est.ev_lo_usd:.2f}/contract, n={est.n}, alpha={alpha:.4f}")
        return Decision(now, Action.LONG if direction == 1 else Action.SHORT, contracts=verdict.contracts,
                        reasons=[why, *verdict.reasons], **base)
