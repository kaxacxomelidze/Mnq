"""Event-driven futures backtester (audit A-03, spec Phase 8).

Runs the REAL DecisionEngine and RiskManager bar by bar; only the broker is simulated.

Timeline for bar t (index = OPEN time, decision at its close):
  1. if a position is open: resolve TP/SL inside bar t (same rules as research labels:
     TP limit needs trade-through, stop gaps fill at the open + stop slippage, both in one
     bar -> stop first and flagged ambiguous)
  2. mark-to-market at close of t -> RiskManager.update_unrealized
  3. at the close: time exit (horizon), forced flatten (risk/session) or engine CLOSE
     -> market exit at close of t, adverse spread + slippage
  4. flat and no pending order: engine.decide(); a LONG/SHORT becomes a market order that
     fills at the OPEN of bar t+1+latency (adverse half-spread + slippage), or is rejected /
     partially filled with the configured probabilities. The bracket is attached to the FILL
     price. Fills are reported to the RiskManager only when they happen.
No fill is assumed that the bar's prices could not have produced.
"""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from mnq.config import CostConfig, Settings
from mnq.decision.engine import Action, Bars, DecisionEngine, EngineParams
from mnq.features import BAR_1M, feature_arrays, snapshot
from mnq.instrument import MNQ, Instrument
from mnq.quant.expected_value import bracket_economics
from mnq.quant.stats import max_drawdown, performance_report
from mnq.research.edge_store import EdgeStore
from mnq.risk.manager import RiskManager, TradeIntent
from mnq.session import session_bucket, trading_day


@dataclass(frozen=True)
class SimConfig:
    latency_bars: int = 0            # extra bars between decision and entry fill
    reject_prob: float = 0.0         # broker/exchange reject of the entry order
    partial_fill_prob: float = 0.0   # entry fills only part of the requested size
    seed: int = 0


@dataclass
class Trade:
    entry_ts: str
    exit_ts: str
    direction: int
    contracts: int
    entry_price: float
    exit_price: float
    tp_points: float
    sl_points: float
    exit_reason: str
    bars_held: int
    gross_usd: float
    costs_usd: float
    net_usd: float
    ambiguous: bool
    setup_key: str
    regime: str
    session: str
    ev_lo_usd: float


@dataclass
class _Position:
    direction: int
    contracts: int
    entry_idx: int
    entry_price: float
    tp_lvl: float
    sl_lvl: float
    tp_points: float
    sl_points: float
    entry_cost: float       # commission+fees entry side (USD, total)
    spread_slip_cost: float  # entry spread+slippage already in the price (USD, for cost share)
    setup_key: str
    regime: str
    session: str
    ev_lo: float


@dataclass
class BacktestResult:
    trades: list[Trade]
    equity: pd.Series                   # equity at each bar close (mark-to-market)
    decisions: int
    no_trade_reasons: Counter
    rejects: int
    partial_fills: int
    risk_events: list[str]
    source: str
    metrics: dict = field(default_factory=dict)

    def trade_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(t) for t in self.trades])


def _reason_bucket(reason: str) -> str:
    return reason.split(":")[0].split("(")[0].strip()[:60]


class FuturesBacktester:
    def __init__(self, settings: Settings, edge_store: EdgeStore, params: EngineParams = EngineParams(),
                 sim: SimConfig = SimConfig(), instrument: Instrument = MNQ, risk: RiskManager | None = None,
                 events=None):
        self.s, self.store, self.p, self.sim, self.inst = settings, edge_store, params, sim, instrument
        self.risk = risk or RiskManager(settings.risk)
        self.engine = DecisionEngine(settings, edge_store, self.risk, params, instrument, events)
        self.rng = np.random.default_rng(sim.seed)

    # ------------------------------------------------------------------ helpers
    def _market_px(self, px: float, direction: int, opening: bool) -> float:
        c, t = self.s.costs, self.inst.tick_size
        adverse = (c.half_spread_ticks + c.entry_slippage_ticks) * t
        sgn = direction if opening else -direction
        return px + sgn * adverse

    def _side_cost(self, q: int) -> float:
        c = self.s.costs
        return q * (c.commission_per_side + c.exchange_fee_per_side)

    def _close(self, pos: _Position, i: int, ts: datetime, px: float, reason: str, ambiguous: bool,
               idx) -> Trade:
        pv = self.inst.point_value
        gross = (px - pos.entry_price) * pos.direction * pv * pos.contracts
        costs = pos.entry_cost + self._side_cost(pos.contracts)
        net = gross - costs
        self.risk.record_closed_trade(net, ts)
        self.risk.update_position(0, 0)
        tr = Trade(idx[pos.entry_idx].isoformat(), ts.isoformat(), pos.direction, pos.contracts,
                   pos.entry_price, px, pos.tp_points, pos.sl_points, reason, i - pos.entry_idx + 1,
                   gross, costs + pos.spread_slip_cost, net, ambiguous, pos.setup_key, pos.regime,
                   pos.session, pos.ev_lo)
        return tr

    # ------------------------------------------------------------------ main loop
    def run(self, df: pd.DataFrame, start: int | None = None, end: int | None = None,
            bar_length: timedelta = BAR_1M) -> BacktestResult:
        p, c_cfg, tick, pv = self.p, self.s.costs, self.inst.tick_size, self.inst.point_value
        o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        idx = df.index
        n = len(df)
        fa = feature_arrays(h, l, c, p.features)
        start = max(p.min_bars - 1, start or 0)
        end = n if end is None else min(end, n)
        through = c_cfg.limit_through_ticks * tick
        trades: list[Trade] = []
        equity = np.full(n, np.nan)
        reasons: Counter = Counter()
        decisions = rejects = partials = 0
        pos: _Position | None = None
        pending: dict | None = None

        for i in range(start, end):
            ts = idx[i].to_pydatetime() + bar_length          # close of bar i
            self.risk.on_clock(ts)
            # ---- pending entry fills at the open of bar i
            if pending is not None and pending["fill_idx"] == i:
                d = pending
                pending = None
                if self.rng.random() < self.sim.reject_prob:
                    rejects += 1
                    reasons["entry rejected by broker (sim)"] += 1
                else:
                    q = d["contracts"]
                    if q > 1 and self.rng.random() < self.sim.partial_fill_prob:
                        q = int(self.rng.integers(1, q))
                        partials += 1
                    fill = self._market_px(o[i], d["dir"], True)
                    tp_lvl = fill + d["dir"] * d["tp"]
                    sl_lvl = fill - d["dir"] * d["sl"]
                    econ = bracket_economics(d["tp"], d["sl"], c_cfg, self.inst, d["atr"])
                    self.risk.update_position(1, q)
                    self.risk.on_fill(TradeIntent(d["dir"], d["contracts"], d["risk"]), q, econ.net_loss)
                    pos = _Position(d["dir"], q, i, fill, tp_lvl, sl_lvl, d["tp"], d["sl"], self._side_cost(q),
                                    (c_cfg.half_spread_ticks + c_cfg.entry_slippage_ticks) * tick * pv * q,
                                    d["key"], d["regime"], d["session"], d["ev_lo"])
            # ---- intrabar bracket resolution
            if pos is not None:
                dr = pos.direction
                gap_stop = i > pos.entry_idx and ((o[i] <= pos.sl_lvl) if dr == 1 else (o[i] >= pos.sl_lvl))
                hit_sl = (l[i] <= pos.sl_lvl) if dr == 1 else (h[i] >= pos.sl_lvl)
                hit_tp = (h[i] >= pos.tp_lvl + through) if dr == 1 else (l[i] <= pos.tp_lvl - through)
                stop_slip = max(c_cfg.stop_slippage_ticks * tick,
                                c_cfg.stop_slippage_atr_frac * fa.atr[pos.entry_idx - 1] if c_cfg.stop_slippage_atr_frac else 0)
                if gap_stop or hit_sl:
                    base = o[i] if gap_stop else pos.sl_lvl
                    px = base - dr * stop_slip
                    trades.append(self._close(pos, i, ts, px, "stop_gap" if gap_stop else "stop",
                                              bool(hit_tp and not gap_stop), idx))
                    pos = None
                elif hit_tp:
                    trades.append(self._close(pos, i, ts, pos.tp_lvl, "target", False, idx))
                    pos = None
            # ---- mark to market
            if pos is not None:
                self.risk.update_unrealized((c[i] - pos.entry_price) * pos.direction * pv * pos.contracts, ts)
            equity[i] = self.risk.current_equity
            if i >= end - 1:
                break
            # ---- decisions at the close
            feats = snapshot(ts, c, fa, i, p.features)
            bars = Bars(ts, o[i:i + 1], h[i:i + 1], l[i:i + 1], c[i:i + 1], idx[i].to_pydatetime(), bar_length)
            if pos is not None:
                held = i - pos.entry_idx + 1
                dec = self.engine.decide(bars, position_qty=pos.contracts * pos.direction, features=feats)
                why = None
                if dec.action is Action.CLOSE_POSITION:
                    why = "forced: " + dec.reasons[0]
                elif held >= p.horizon:
                    why = "time_exit"
                if why:
                    px = self._market_px(c[i], pos.direction, False)
                    trades.append(self._close(pos, i, ts, px, why, False, idx))
                    pos = None
                    equity[i] = self.risk.current_equity
                continue
            if pending is not None:
                continue
            dec = self.engine.decide(bars, features=feats)
            decisions += 1
            if dec.action in (Action.LONG, Action.SHORT):
                fill_idx = i + 1 + self.sim.latency_bars
                if fill_idx < end:
                    pending = {"fill_idx": fill_idx, "dir": 1 if dec.action is Action.LONG else -1,
                               "contracts": dec.contracts, "tp": dec.tp_points, "sl": dec.sl_points,
                               "atr": feats.atr, "risk": dec.metrics["candidates"] and
                               next(x["net_loss_usd"] for x in dec.metrics["candidates"] if x["key"] == dec.setup_key),
                               "key": dec.setup_key, "regime": feats.regime.regime.value,
                               "session": session_bucket(ts), "ev_lo": dec.ev_lo_usd}
            else:
                reasons[_reason_bucket(dec.reasons[0]) if dec.reasons else "unspecified"] += 1
        if pos is not None:                                   # end of data: exit at last close
            i = end - 1
            ts = idx[i].to_pydatetime() + bar_length
            trades.append(self._close(pos, i, ts, self._market_px(c[i], pos.direction, False), "end_of_data",
                                      False, idx))
            equity[i] = self.risk.current_equity
        eq = pd.Series(equity, index=idx).iloc[start:end].ffill()
        res = BacktestResult(trades, eq, decisions, reasons, rejects, partials, list(self.risk.state.events),
                             df.attrs.get("source", "unknown"))
        res.metrics = backtest_metrics(res, self.s.risk.account_equity)
        return res


# ---------------------------------------------------------------------- metrics
def _dd_duration(equity: np.ndarray) -> int:
    peak, run, best = -math.inf, 0, 0
    for x in equity:
        if x >= peak:
            peak, run = x, 0
        else:
            run += 1
            best = max(best, run)
    return best


def _group(tf: pd.DataFrame, col: str) -> dict:
    out = {}
    for k, g in tf.groupby(col):
        out[str(k)] = {"n": int(len(g)), "net_usd": float(g.net_usd.sum()),
                       "win_rate": float((g.net_usd > 0).mean()), "avg_usd": float(g.net_usd.mean())}
    return out


def backtest_metrics(res: BacktestResult, start_equity: float) -> dict:
    tf = res.trade_frame()
    m: dict = {"source": res.source, "decisions": res.decisions, "rejects": res.rejects,
               "partial_fills": res.partial_fills,
               "no_trade_reasons": dict(res.no_trade_reasons.most_common(10))}
    eq = res.equity.dropna()
    if len(eq):
        daily = eq.groupby([trading_day(t.to_pydatetime()) for t in eq.index]).last()
        daily_pnl = np.diff(np.r_[start_equity, daily.to_numpy()])
        m["days"] = int(len(daily))
        m["equity_max_dd_usd"] = float(max_drawdown(eq.to_numpy() - start_equity))
        m["dd_duration_bars"] = _dd_duration(eq.to_numpy())
        m["dd_duration_days"] = _dd_duration(daily.to_numpy())
        ann = float(np.mean(daily_pnl) * 252) if daily_pnl.size else 0.0
        m["calmar"] = ann / m["equity_max_dd_usd"] if m["equity_max_dd_usd"] > 0 else None
    else:
        daily_pnl = np.array([])
    if tf.empty:
        m["n_trades"] = 0
        return m
    m["n_trades"] = int(len(tf))
    m["performance"] = performance_report(tf.net_usd.to_numpy(),
                                          daily_pnl if daily_pnl.size >= 2 else None).to_dict()
    gross_abs = float(tf.gross_usd.abs().sum())
    m["total_costs_usd"] = float(tf.costs_usd.sum())
    m["cost_share_of_gross"] = m["total_costs_usd"] / gross_abs if gross_abs else None
    m["ambiguous_exits"] = int(tf.ambiguous.sum())
    m["exit_reasons"] = tf.exit_reason.str.split(":").str[0].value_counts().to_dict()
    m["avg_bars_held"] = float(tf.bars_held.mean())
    tf["month"] = tf.entry_ts.str[:7]
    for col in ("regime", "session", "month", "setup_key"):
        m[f"by_{col}"] = _group(tf, col)
    return m


def cost_sensitivity(df: pd.DataFrame, settings: Settings, edge_store: EdgeStore, params: EngineParams,
                     multipliers=(1.0, 1.5, 2.0), sim: SimConfig = SimConfig(), start: int | None = None) -> dict:
    """Re-run with all execution costs scaled. An edge that dies at 1.5x costs is fragile."""
    out = {}
    for mlt in multipliers:
        c = settings.costs
        costs = CostConfig(c.commission_per_side * mlt, c.exchange_fee_per_side * mlt, c.half_spread_ticks * mlt,
                           c.entry_slippage_ticks * mlt, c.stop_slippage_ticks * mlt,
                           c.stop_slippage_atr_frac * mlt, c.limit_through_ticks)
        s2 = replace(settings, costs=costs)
        store = EdgeStore(s2.stats, costs, edge_store.instrument, edge_store.model_version)
        store._setups = edge_store._setups               # same evidence, re-priced with new costs
        r = FuturesBacktester(s2, store, params, sim).run(df, start=start)
        out[f"x{mlt:g}"] = {"n_trades": r.metrics["n_trades"],
                            "net_usd": float(sum(t.net_usd for t in r.trades)),
                            "max_dd_usd": r.metrics.get("equity_max_dd_usd")}
    return out
