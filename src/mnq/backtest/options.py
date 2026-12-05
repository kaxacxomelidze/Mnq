"""Options (iron condor) backtest on STORED historical chain snapshots (audit step 6).

There is no options data in this repository. This module replays snapshots that YOU load
(`load_chain_snapshots`) through the same decision path as live (`decide_condor_from_chain`):
  - entries: only from executable quotes (natural credit), only if the RiskManager approves;
  - marks/exits: buy-back at NATURAL (ask for shorts, bid for longs) from that snapshot's quotes;
    a leg without a usable quote => position cannot be marked/closed that step (counted);
  - exits: take-profit at cfg.take_profit of credit, or at cfg.exit_dte, or forced by risk;
  - IV-rank history is built ONLINE from each snapshot's 30D constant-maturity ATM IV
    (no look-ahead); no trading until `min_iv_history` observations exist;
  - realized-vol forecast is supplied by the caller as a function of time (must be causal).
"""
from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from mnq.options.chain import ContractSpec, LiquidityConfig, OptionChain, OptionQuote, constant_maturity_atm_iv
from mnq.options.iron_condor import OptionsConfig, decide_condor_from_chain
from mnq.quant.stats import performance_report
from mnq.risk.manager import RiskManager


def load_chain_snapshots(path: str | Path, spec: ContractSpec, rate: float = 0.0) -> list[OptionChain]:
    """CSV/Parquet columns: ts, underlying, expiry, strike, type (C/P), bid, ask, open_interest, volume."""
    path = Path(path)
    raw = pd.read_parquet(path) if path.suffix.lower() in (".parquet", ".pq") else pd.read_csv(path)
    raw.columns = [c.strip().lower() for c in raw.columns]
    need = {"ts", "underlying", "expiry", "strike", "type", "bid", "ask", "open_interest", "volume"}
    if need - set(raw.columns):
        raise ValueError(f"missing columns: {sorted(need - set(raw.columns))}")
    raw["ts"] = pd.to_datetime(raw["ts"], utc=True)
    raw["expiry"] = pd.to_datetime(raw["expiry"]).dt.date
    out = []
    for ts, g in raw.groupby("ts", sort=True):
        F = float(g["underlying"].iloc[0])
        quotes = [OptionQuote(r.expiry, float(r.strike), str(r.type).upper().startswith("C"), float(r.bid),
                              float(r.ask), int(r.open_interest), int(r.volume), ts.to_pydatetime())
                  for r in g.itertuples()]
        out.append(OptionChain(F, ts.to_pydatetime(), quotes, spec, rate, source=str(path)))
    return out


@dataclass
class CondorTrade:
    entry_ts: str
    exit_ts: str
    expiry: str
    contracts: int
    strikes: tuple[float, float, float, float]
    credit_points: float
    exit_debit_points: float
    max_loss_usd: float
    exit_reason: str
    net_usd: float
    days_held: float


@dataclass
class _Open:
    entry_ts: datetime
    expiry: object
    contracts: int
    strikes: tuple[float, float, float, float]
    credit: float
    max_loss: float


@dataclass
class OptionsBacktestResult:
    trades: list[CondorTrade]
    decisions: int
    no_trade_reasons: dict
    unmarkable_steps: int
    equity: list[tuple[str, float]]
    metrics: dict = field(default_factory=dict)


def natural_debit(chain: OptionChain, expiry, strikes) -> float | None:
    kpl, kps, kcs, kcl = strikes
    q = [chain.get(expiry, kps, False), chain.get(expiry, kcs, True),
         chain.get(expiry, kpl, False), chain.get(expiry, kcl, True)]
    if any(x is None or x.ask <= 0 for x in q[:2]) or any(x is None or x.bid < 0 for x in q[2:]):
        return None
    return q[0].ask + q[1].ask - q[2].bid - q[3].bid


class OptionsBacktester:
    def __init__(self, cfg: OptionsConfig, risk: RiskManager, liquidity: LiquidityConfig = LiquidityConfig(),
                 min_iv_history: int = 60, n_paths: int = 1500, allow_unverified_spec: bool = False):
        self.cfg, self.risk, self.liq = cfg, risk, liquidity
        self.min_hist, self.n_paths, self.allow_unverified = min_iv_history, n_paths, allow_unverified_spec

    def run(self, chains: list[OptionChain], rv_forecast: Callable[[datetime], object]) -> OptionsBacktestResult:
        cfg, mult = self.cfg, None
        hist: list[float] = []
        trades: list[CondorTrade] = []
        reasons: dict[str, int] = {}
        pos: _Open | None = None
        decisions = unmarkable = 0
        equity = []
        for ch in chains:
            now = ch.ts
            mult = ch.spec.multiplier
            self.risk.on_clock(now)
            # ---- manage an open position
            if pos is not None:
                debit = natural_debit(ch, pos.expiry, pos.strikes)
                dte = ch.dte(pos.expiry, now)
                if debit is None:
                    unmarkable += 1
                    if dte <= 0:
                        # could not close before expiry: settle at intrinsic vs the futures price and FLAG it
                        # (live, this is an assignment into futures and needs manual handling)
                        kpl, kps, kcs, kcl = pos.strikes
                        F = ch.F
                        debit = (max(0, kps - F) - max(0, kpl - F) + max(0, F - kcs) - max(0, F - kcl))
                        net = (pos.credit - debit) * mult * pos.contracts - 4 * cfg.commission_per_leg * pos.contracts
                        self.risk.record_closed_trade(net, now)
                        self.risk.update_position(0, 0, options_loss_in_use=0.0)
                        trades.append(CondorTrade(pos.entry_ts.isoformat(), now.isoformat(), str(pos.expiry),
                                                  pos.contracts, pos.strikes, pos.credit, debit, pos.max_loss,
                                                  "UNRESOLVED_EXPIRY", net,
                                                  (now - pos.entry_ts).total_seconds() / 86400))
                        pos = None
                else:
                    pnl_open = (pos.credit - debit) * mult * pos.contracts
                    self.risk.update_unrealized(pnl_open, now)
                    flat, why = self.risk.flatten_required(now)
                    reason = None
                    if pos.credit - debit >= cfg.take_profit * pos.credit:
                        reason = "take_profit"
                    elif dte <= cfg.exit_dte:
                        reason = "exit_dte"
                    elif flat:
                        reason = "forced: " + why
                    if reason:
                        net = pnl_open - 2 * 4 * cfg.commission_per_leg * pos.contracts
                        self.risk.record_closed_trade(net, now)
                        self.risk.update_position(0, 0, options_loss_in_use=0.0)
                        trades.append(CondorTrade(pos.entry_ts.isoformat(), now.isoformat(), str(pos.expiry),
                                                  pos.contracts, pos.strikes, pos.credit, debit, pos.max_loss,
                                                  reason, net, (now - pos.entry_ts).total_seconds() / 86400))
                        pos = None
            # ---- online constant-maturity IV history (after management, before deciding)
            try:
                cm = constant_maturity_atm_iv(ch, now, 30)
            except ValueError:
                cm = math.nan
            equity.append((now.isoformat(), self.risk.current_equity))
            if pos is not None:
                if math.isfinite(cm):
                    hist.append(cm)
                continue
            if len(hist) < self.min_hist:
                reasons["warm-up: IV history"] = reasons.get("warm-up: IV history", 0) + 1
                if math.isfinite(cm):
                    hist.append(cm)
                continue
            decisions += 1
            d = decide_condor_from_chain(ch, now, np.asarray(hist), rv_forecast(now), self.risk, cfg, self.liq,
                                         n_paths=self.n_paths, allow_unverified_spec=self.allow_unverified)
            if math.isfinite(cm):
                hist.append(cm)
            if d.executable:
                c = d.condor
                strikes = (c["put_long"], c["put_short"], c["call_short"], c["call_long"])
                expiry = pd.Timestamp(d.context["expiry"]).date()
                pos = _Open(now, expiry, d.contracts, strikes, c["credit_points"], c["max_loss_usd"])
                self.risk.update_position(1, d.contracts, options_loss_in_use=c["max_loss_usd"] * d.contracts)
            else:
                msg = d.reasons[1] if len(d.reasons) > 1 else (d.reasons[0].split("|")[-1] if d.reasons else "?")
                key = re.sub(r"[-+]?\d+(\.\d+)?", "#", msg.split(":")[0]).strip()[:60]
                reasons[key] = reasons.get(key, 0) + 1
        res = OptionsBacktestResult(trades, decisions, reasons, unmarkable, equity)
        pnl = np.array([t.net_usd for t in trades])
        res.metrics = {"n_trades": len(trades), "unmarkable_steps": unmarkable,
                       "exit_reasons": pd.Series([t.exit_reason.split(":")[0] for t in trades]).value_counts().to_dict()
                       if trades else {},
                       "performance": performance_report(pnl).to_dict() if pnl.size >= 2 else None,
                       "unresolved_expiries": sum(t.exit_reason == "UNRESOLVED_EXPIRY" for t in trades),
                       "worst_trade_usd": float(pnl.min()) if pnl.size else None,
                       "max_loss_respected": bool(all(-t.net_usd <= t.max_loss_usd * t.contracts + 1e-6
                                                       for t in trades))}
        return res
