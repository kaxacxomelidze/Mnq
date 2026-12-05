"""Paper trading loop: real DecisionEngine + RiskManager + ExecutionManager, SimBroker fills.

Bars arrive one at a time (a replay of stored bars here; a live feed later). On each completed
bar: the broker simulates fills, execution events are processed, P/L is marked, then the engine
decides at the bar close. Decision ids are deterministic (model version + decision time), so a
restarted loop replaying the same bar can never send the same order twice. Every
`reconcile_every` bars the execution state is reconciled with the broker.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import timedelta

import pandas as pd

from mnq.config import Settings
from mnq.decision.engine import Action, Bars, DecisionEngine, EngineParams
from mnq.execution.manager import ExecutionManager
from mnq.execution.sim_broker import SimBroker
from mnq.features import BAR_1M, feature_arrays, snapshot
from mnq.research.edge_store import EdgeStore
from mnq.risk.manager import RiskManager, TradeIntent


@dataclass
class PaperReport:
    bars: int = 0
    decisions: int = 0
    entries_sent: int = 0
    closed_trades: list = field(default_factory=list)
    reconcile_mismatches: int = 0
    emergency_flattens: int = 0
    log: list = field(default_factory=list)


class PaperTrader:
    def __init__(self, settings: Settings, store: EdgeStore, params: EngineParams = EngineParams(),
                 broker: SimBroker | None = None, risk: RiskManager | None = None, reconcile_every: int = 15,
                 bar_length: timedelta = BAR_1M):
        self.s, self.p, self.bar = settings, params, bar_length
        self.risk = risk or RiskManager(settings.risk)
        self.broker = broker or SimBroker(settings.costs, start_equity=settings.risk.account_equity)
        self.broker.connect()
        self.exec = ExecutionManager(self.broker, self.risk, settings.costs)
        self.engine = DecisionEngine(settings, store, self.risk, params)
        self.reconcile_every = reconcile_every
        self.report = PaperReport()

    def run(self, df: pd.DataFrame, start: int) -> PaperReport:
        o, h, l, c = (df[k].to_numpy(float) for k in ("open", "high", "low", "close"))
        fa = feature_arrays(h, l, c, self.p.features)
        rep = self.report
        for i in range(max(start, self.p.min_bars - 1), len(df)):
            t_open = df.index[i].to_pydatetime()
            t_close = t_open + self.bar
            self.broker.on_bar(t_open, t_close, o[i], h[i], l[i], c[i])
            self.exec.process_events(t_close)
            if self.exec.position:
                self.risk.update_unrealized((c[i] - self.exec.avg_entry) * self.exec.position
                                            * self.exec.inst.point_value, t_close)
            else:
                self.risk.on_clock(t_close)
            rep.bars += 1
            if rep.bars % self.reconcile_every == 0:
                if self.exec.reconcile(t_close):
                    rep.reconcile_mismatches += 1
            feats = snapshot(t_close, c, fa, i, self.p.features)
            bars = Bars(t_close, o[i:i + 1], h[i:i + 1], l[i:i + 1], c[i:i + 1], t_open, self.bar)
            if self.exec.position:
                d = self.engine.decide(bars, position_qty=self.exec.position, features=feats)
                if d.action is Action.CLOSE_POSITION:
                    self.exec.flatten(t_close, d.reasons[0])
                continue
            if self.exec._working(("entry", "exit")):
                continue
            d = self.engine.decide(bars, features=feats)
            rep.decisions += 1
            if d.action in (Action.LONG, Action.SHORT):
                direction = 1 if d.action is Action.LONG else -1
                cand = next(x for x in d.metrics["candidates"] if x["key"] == d.setup_key)
                did = f"{self.engine.edges.model_version}|{t_close.isoformat()}|{d.setup_key}"
                if self.exec.submit_bracket(did, direction, d.contracts, d.tp_points, d.sl_points,
                                            TradeIntent(direction, d.contracts, cand["net_loss_usd"]), t_close):
                    rep.entries_sent += 1
        rep.closed_trades = list(self.exec.closed_trades)
        rep.emergency_flattens = sum("EMERGENCY" in x for x in self.exec.events_log)
        rep.log = self.exec.events_log
        return rep
