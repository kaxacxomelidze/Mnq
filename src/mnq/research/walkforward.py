"""Walk-forward validation with purging and embargo (audit D-03, F-04).

Fold k:  train = bars [train_start, train_end)       -> EdgeStore (labels purged inside)
         gap   = embargo bars (no train, no test)
         test  = bars [test_start, test_end)          -> out-of-sample events
Only TEST results are reported. Features for the test window are computed with history that
ends at each bar (causal), so warm-up bars before test_start may be READ but never LABELED.

Per fold and pooled, the report contains:
  - calibration of P(TP first) on OOS events (Brier, log loss, ECE, reliability, slope)
  - the event-level OOS P/L of setups the edge store marked EVIDENCED at train time
    (1 contract per event, costs included) — a necessary, not sufficient, check before the
    full event-driven backtest.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from mnq.config import Settings
from mnq.decision.engine import EngineParams
from mnq.quant.calibration import CalibrationReport, calibration_report
from mnq.quant.expected_value import bracket_economics
from mnq.quant.stats import performance_report
from mnq.research.build import historical_features, iter_events, record_event
from mnq.research.edge_store import EdgeStore, EVState


@dataclass(frozen=True)
class Fold:
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def make_folds(n: int, train_bars: int, test_bars: int, embargo: int, step: int | None = None,
               anchored: bool = False) -> list[Fold]:
    if min(train_bars, test_bars) <= 0 or embargo < 0:
        raise ValueError("train/test sizes must be > 0 and embargo >= 0")
    step = step or test_bars
    folds, k = [], 0
    while True:
        train_end = train_bars + k * step
        test_start = train_end + embargo
        test_end = test_start + test_bars
        if test_end > n:
            break
        folds.append(Fold(0 if anchored else train_end - train_bars, train_end, test_start, test_end))
        k += 1
    return folds


@dataclass
class FoldResult:
    fold: Fold
    n_train_events: int
    n_test_events: int
    n_setups: int
    predictions: np.ndarray
    outcomes: np.ndarray
    trade_pnl: np.ndarray
    calibration: CalibrationReport | None


@dataclass
class WalkForwardReport:
    folds: list[FoldResult] = field(default_factory=list)
    pooled_calibration: CalibrationReport | None = None
    oos_trades: int = 0
    oos_performance: dict | None = None

    def summary(self) -> dict:
        return {
            "n_folds": len(self.folds),
            "oos_events": int(sum(f.n_test_events for f in self.folds)),
            "oos_trades": self.oos_trades,
            "calibration": None if self.pooled_calibration is None else {
                k: v for k, v in asdict(self.pooled_calibration).items() if k != "bins"}
            | {"verdict": self.pooled_calibration.verdict()},
            "oos_performance": self.oos_performance,
        }


def walk_forward(df: pd.DataFrame, settings: Settings, p: EngineParams, train_bars: int, test_bars: int,
                 embargo: int | None = None, anchored: bool = False) -> WalkForwardReport:
    embargo = p.horizon if embargo is None else embargo
    folds = make_folds(len(df), train_bars, test_bars, embargo, anchored=anchored)
    if not folds:
        raise ValueError("not enough data for one fold")
    rep = WalkForwardReport()
    all_p, all_y, all_pnl = [], [], []
    for f in folds:
        train = df.iloc[f.train_start:f.train_end]
        store = EdgeStore(settings.stats, settings.costs)
        tf = historical_features(train, p)
        n_train = 0
        for e in iter_events(train, settings, p, tf):
            record_event(store, e)
            n_train += 1
        # test: read history from train_start (causal warm-up), label only inside [test_start, test_end)
        hist = df.iloc[f.train_start:f.test_end]
        hf = historical_features(hist, p)
        off = f.test_start - f.train_start
        preds, outs, pnl = [], [], []
        alpha = store.alpha_effective()
        for e in iter_events(hist, settings, p, hf, lo=off, hi=len(hist)):
            est = store.estimate(e.key, e.tp_points, e.sl_points, alpha, e.atr)
            preds.append(est.p_win)
            outs.append(1.0 if e.event.label == 1 else 0.0)
            if est.ev_state == EVState.EVIDENCED:
                econ = bracket_economics(e.tp_points, e.sl_points, settings.costs, atr_points=e.atr)
                pv = 2.0
                if e.event.label == 1:
                    pnl.append(econ.net_win)
                elif e.event.label == -1:
                    pnl.append(e.event.exit_points * pv - econ.stop_slippage_usd - econ.fixed_cost_usd)
                else:
                    pnl.append(e.event.exit_points * pv - econ.market_exit_usd - econ.fixed_cost_usd)
        P, Y = np.asarray(preds), np.asarray(outs)
        cal = calibration_report(P, Y) if P.size >= 20 and 0 < Y.mean() < 1 else None
        rep.folds.append(FoldResult(f, n_train, P.size, store.n_setups, P, Y, np.asarray(pnl), cal))
        all_p.append(P), all_y.append(Y), all_pnl.append(np.asarray(pnl))
    P, Y = np.concatenate(all_p), np.concatenate(all_y)
    if P.size >= 20 and 0 < Y.mean() < 1:
        rep.pooled_calibration = calibration_report(P, Y)
    pnl = np.concatenate(all_pnl)
    rep.oos_trades = int(pnl.size)
    if pnl.size >= 2:
        rep.oos_performance = performance_report(pnl).to_dict()
    return rep
