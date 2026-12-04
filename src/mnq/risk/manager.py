"""Risk manager: the final authority on every entry, futures AND options.

See docs/ARCHITECTURE.md §9 and docs/AUDIT.md (R-01..R-06, O-01).

It answers:
  evaluate(intent, now)   -> may this entry go out, and with how many contracts?
  flatten_required(now)   -> must open positions be closed right now?
It never increases size: it only approves, reduces or vetoes.

State is persisted on every change when a RiskStateStore is attached (restart-safe).
"""
from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta

from mnq.config import RiskConfig
from mnq.risk.store import RiskStateStore
from mnq.session import FUTURES_SESSION, SessionConfig, entry_allowed, must_flatten, trading_day

log = logging.getLogger("mnq.risk")


@dataclass(frozen=True)
class TradeIntent:
    direction: int               # +1 long / -1 short (options: +1 = sell premium structure)
    contracts: int               # requested by sizing
    risk_per_contract: float     # USD lost per contract/structure in the worst defined case (incl. costs)
    kind: str = "futures"        # "futures" | "options"


@dataclass(frozen=True)
class RiskVerdict:
    approved: bool
    contracts: int
    reasons: tuple[str, ...]
    checks: dict

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RiskState:
    equity: float
    start_equity: float
    peak_equity: float
    day: date | None = None
    day_start_equity: float = 0.0
    realized_today: float = 0.0
    unrealized: float = 0.0
    total_realized: float = 0.0
    consecutive_losses: int = 0
    cooldown_until: datetime | None = None
    open_positions: int = 0
    open_contracts: int = 0
    options_loss_in_use: float = 0.0
    kill_switch: bool = False
    kill_reason: str = ""
    execution_uncertain: bool = False
    data_stale: bool = False
    account_state_known: bool = True
    day_locked: bool = False
    day_lock_reason: str = ""
    floor_locked: bool = False
    trading_days: int = 0
    best_day_pnl: float = 0.0
    events: list[str] = field(default_factory=list)


class RiskManager:
    def __init__(self, cfg: RiskConfig, session_cfg: SessionConfig = FUTURES_SESSION,
                 store: RiskStateStore | None = None, require_account_sync: bool = False):
        """require_account_sync=True (paper/live): entries are vetoed until mark_account_synced()
        has been called with broker-confirmed equity and positions."""
        cfg.validate()
        self.cfg = cfg
        self.session_cfg = session_cfg
        self.store = store
        loaded = store.load(RiskState) if store is not None else None
        if loaded is not None:
            self.state = loaded
            self.state.events = store.events()
            if require_account_sync:
                self.state.account_state_known = False
            log.info("risk state restored from store (version %s)", store.version)
        else:
            eq = cfg.account_equity
            self.state = RiskState(equity=eq, start_equity=eq, peak_equity=eq, day_start_equity=eq,
                                   account_state_known=not require_account_sync)
            self._persist()

    # ------------------------------------------------------------------ persistence
    def _persist(self) -> None:
        if self.store is not None:
            self.store.save(self.state)

    def _event(self, msg: str) -> None:
        log.warning(msg)
        self.state.events.append(msg)
        self.state.events = self.state.events[-200:]
        if self.store is not None:
            self.store.append_event(msg)

    # ------------------------------------------------------------------ derived
    @property
    def daily_pnl(self) -> float:
        return self.state.realized_today + self.state.unrealized

    @property
    def remaining_daily_loss(self) -> float:
        return max(0.0, self.cfg.max_daily_loss + min(0.0, self.daily_pnl))

    @property
    def drawdown_floor(self) -> float:
        mode = self.cfg.effective_drawdown_mode
        base = self.state.start_equity if mode == "static" else self.state.peak_equity
        floor = base - self.cfg.max_drawdown
        if mode != "static" and self.cfg.drawdown_lock is not None:
            floor = min(floor, self.cfg.drawdown_lock)
        return floor

    @property
    def current_equity(self) -> float:
        return self.state.equity + self.state.unrealized

    @property
    def distance_to_drawdown_floor(self) -> float:
        return max(0.0, self.current_equity - self.drawdown_floor)

    # ------------------------------------------------------------------ clock
    def roll_day(self, now: datetime) -> None:
        d = trading_day(now)
        s = self.state
        if s.day == d:
            return
        if s.day is not None:
            # close of previous day: EOD trailing peak update, stats
            if self.cfg.effective_drawdown_mode == "eod_trailing":
                s.peak_equity = max(s.peak_equity, s.equity + s.unrealized)
            s.best_day_pnl = max(s.best_day_pnl, s.realized_today)
            if s.realized_today != 0:
                s.trading_days += 1
        s.day = d
        s.day_start_equity = s.equity
        s.realized_today = 0.0
        s.day_locked = False
        s.day_lock_reason = ""
        # consecutive_losses and cooldown deliberately carry across days (conservative)
        self._persist()

    def on_clock(self, now: datetime) -> None:
        self.roll_day(now)
        self._check_hard_limits()
        self._persist()

    # ------------------------------------------------------------------ controls
    def engage_kill_switch(self, reason: str) -> None:
        if not self.state.kill_switch:
            self._event(f"KILL SWITCH ENGAGED: {reason}")
        self.state.kill_switch = True
        self.state.kill_reason = reason
        self._persist()

    def release_kill_switch(self, operator: str) -> None:
        """Manual only. Refuses while the drawdown limit is breached."""
        if self.current_equity <= self.drawdown_floor:
            raise RuntimeError("cannot release kill switch: account drawdown limit breached")
        self._event(f"kill switch released by {operator}")
        self.state.kill_switch = False
        self.state.kill_reason = ""
        self._persist()

    def set_execution_uncertain(self, flag: bool, reason: str = "") -> None:
        if flag and not self.state.execution_uncertain:
            self._event(f"execution state uncertain: {reason}")
        self.state.execution_uncertain = flag
        self._persist()

    def set_data_stale(self, flag: bool) -> None:
        if flag != self.state.data_stale:
            self.state.data_stale = flag
            self._persist()

    def mark_account_unknown(self, reason: str) -> None:
        self._event(f"account state unknown: {reason}")
        self.state.account_state_known = False
        self._persist()

    def mark_account_synced(self, broker_equity: float, open_positions: int, open_contracts: int,
                            options_loss_in_use: float = 0.0) -> None:
        """Called ONLY with broker-confirmed values after reconciliation (audit R-02)."""
        s = self.state
        if abs(broker_equity - (s.equity + s.unrealized)) > 0.01:
            self._event(f"equity reconciled: internal {s.equity + s.unrealized:.2f} -> broker {broker_equity:.2f}")
        s.equity = broker_equity - s.unrealized
        s.open_positions, s.open_contracts = open_positions, open_contracts
        s.options_loss_in_use = options_loss_in_use
        s.account_state_known = True
        self._check_hard_limits()
        self._persist()

    def update_unrealized(self, pnl_usd: float, now: datetime | None = None) -> None:
        if now is not None:
            self.roll_day(now)
        self.state.unrealized = pnl_usd
        if self.cfg.effective_drawdown_mode == "intraday_trailing":
            self.state.peak_equity = max(self.state.peak_equity, self.current_equity)
        self._check_hard_limits()
        self._persist()

    def update_position(self, open_positions: int, open_contracts: int,
                        options_loss_in_use: float | None = None) -> None:
        """Feed BROKER-CONFIRMED position counts only."""
        self.state.open_positions = open_positions
        self.state.open_contracts = open_contracts
        if options_loss_in_use is not None:
            self.state.options_loss_in_use = options_loss_in_use
        self._persist()

    def on_fill(self, intent: TradeIntent, filled_contracts: int, actual_risk_per_contract: float) -> list[str]:
        """Post-fill validation (audit R-06): recompute risk from the ACTUAL fill."""
        alerts = []
        total = filled_contracts * actual_risk_per_contract
        if actual_risk_per_contract > intent.risk_per_contract * 1.0001:
            alerts.append(f"fill worse than intent: risk/contract {actual_risk_per_contract:.2f} "
                          f"> {intent.risk_per_contract:.2f}")
        if total > self.cfg.max_risk_per_trade + 1e-9:
            alerts.append(f"post-fill risk ${total:.2f} exceeds max risk per trade ${self.cfg.max_risk_per_trade:.2f}")
        if total > self.remaining_daily_loss + 1e-9:
            alerts.append(f"post-fill risk ${total:.2f} exceeds remaining daily allowance ${self.remaining_daily_loss:.2f}")
        for a in alerts:
            self._event("POST-FILL: " + a)
        self._persist()
        return alerts

    def record_closed_trade(self, pnl_usd: float, now: datetime) -> None:
        """Record a BROKER-CONFIRMED closed trade (net of costs)."""
        self.roll_day(now)
        s = self.state
        s.realized_today += pnl_usd
        s.total_realized += pnl_usd
        s.equity += pnl_usd
        s.unrealized = 0.0
        if self.cfg.effective_drawdown_mode != "eod_trailing":
            s.peak_equity = max(s.peak_equity, s.equity)
        if pnl_usd < 0:
            s.consecutive_losses += 1
            if s.consecutive_losses >= self.cfg.max_consecutive_losses:
                s.cooldown_until = now + timedelta(minutes=self.cfg.cooldown_minutes)
                self._event(f"{s.consecutive_losses} consecutive losses: cooldown until {s.cooldown_until}")
        elif pnl_usd > 0:
            s.consecutive_losses = 0
        self._check_hard_limits()
        self._check_consistency()
        self._persist()

    def _check_hard_limits(self) -> None:
        s = self.state
        if self.daily_pnl <= -self.cfg.max_daily_loss and not s.day_locked:
            s.day_locked = True
            s.day_lock_reason = f"max daily loss reached ({self.daily_pnl:.2f})"
            self._event(s.day_lock_reason)
        if self.current_equity <= self.drawdown_floor:
            self.engage_kill_switch(
                f"account drawdown limit: equity {self.current_equity:.2f} <= floor {self.drawdown_floor:.2f}")

    def _check_consistency(self) -> None:
        tgt, pct = self.cfg.funded_profit_target, self.cfg.funded_consistency_pct
        if tgt and pct and self.state.realized_today >= pct * tgt and not self.state.day_locked:
            self.state.day_locked = True
            self.state.day_lock_reason = (f"consistency rule: today's profit {self.state.realized_today:.2f} "
                                          f">= {pct:.0%} of target {tgt:.2f}")
            self._event(self.state.day_lock_reason)

    # ------------------------------------------------------------------ queries
    def flatten_required(self, now: datetime) -> tuple[bool, str]:
        self.roll_day(now)
        if self.state.kill_switch:
            return True, f"kill switch: {self.state.kill_reason}"
        if self.daily_pnl <= -self.cfg.max_daily_loss:
            return True, "max daily loss reached"
        if must_flatten(now, self.session_cfg):
            return True, "session end: flatten before daily halt"
        return False, ""

    def evaluate(self, intent: TradeIntent, now: datetime) -> RiskVerdict:
        self.roll_day(now)
        s, c = self.state, self.cfg
        reasons: list[str] = []
        checks: dict = {}

        def veto(msg: str) -> RiskVerdict:
            reasons.append(msg)
            return RiskVerdict(False, 0, tuple(reasons), checks)

        if intent.direction not in (1, -1) or intent.contracts < 0 or intent.risk_per_contract <= 0 \
                or intent.kind not in ("futures", "options"):
            return veto("malformed intent")
        if s.kill_switch:
            return veto(f"kill switch engaged: {s.kill_reason}")
        if not s.account_state_known:
            return veto("account state unknown: broker reconciliation required")
        if s.execution_uncertain:
            return veto("execution state uncertain: reconcile first")
        if s.data_stale:
            return veto("market data stale or gap in lookback")
        if s.day_locked:
            return veto(f"trading locked for the day: {s.day_lock_reason}")
        if s.cooldown_until and now < s.cooldown_until:
            return veto(f"consecutive-loss cooldown until {s.cooldown_until.isoformat()}")
        ok, why = entry_allowed(now, self.session_cfg)
        if not ok:
            return veto(why)
        if s.open_positions >= c.max_positions:
            return veto(f"max simultaneous positions reached ({s.open_positions})")
        if intent.contracts == 0:
            return veto("sizing returned 0 contracts")

        rpc = intent.risk_per_contract
        caps = {
            "requested": intent.contracts,
            "max_contracts": c.max_contracts - s.open_contracts,
            "max_risk_per_trade": math.floor(c.max_risk_per_trade / rpc + 1e-9),
            "remaining_daily_loss": math.floor(self.remaining_daily_loss / rpc + 1e-9),
            "drawdown_distance": math.floor(self.distance_to_drawdown_floor / rpc + 1e-9),
        }
        if intent.kind == "options":
            caps["options_loss_in_use"] = math.floor(
                max(0.0, c.max_options_loss_in_use - s.options_loss_in_use) / rpc + 1e-9)
        checks.update(caps=caps, remaining_daily_loss=self.remaining_daily_loss,
                      distance_to_dd_floor=self.distance_to_drawdown_floor)
        n = min(caps.values())
        binding = min(caps, key=caps.get)
        if n <= 0:
            return veto(f"no risk budget: limited by {binding} (risk/contract ${rpc:.2f})")
        if n < intent.contracts:
            reasons.append(f"size reduced {intent.contracts}->{n} by {binding}")
        reasons.append("approved")
        return RiskVerdict(True, n, tuple(reasons), checks)

    def snapshot(self) -> dict:
        s = self.state
        return {
            "equity": s.equity, "unrealized": s.unrealized, "peak_equity": s.peak_equity,
            "daily_pnl": self.daily_pnl, "remaining_daily_loss": self.remaining_daily_loss,
            "drawdown_mode": self.cfg.effective_drawdown_mode,
            "drawdown_floor": self.drawdown_floor, "distance_to_dd_floor": self.distance_to_drawdown_floor,
            "consecutive_losses": s.consecutive_losses,
            "cooldown_until": s.cooldown_until.isoformat() if s.cooldown_until else None,
            "open_positions": s.open_positions, "open_contracts": s.open_contracts,
            "options_loss_in_use": s.options_loss_in_use,
            "kill_switch": s.kill_switch, "kill_reason": s.kill_reason,
            "account_state_known": s.account_state_known,
            "execution_uncertain": s.execution_uncertain, "data_stale": s.data_stale,
            "day_locked": s.day_locked, "day_lock_reason": s.day_lock_reason,
            "trading_days": s.trading_days, "best_day_pnl": s.best_day_pnl,
        }
