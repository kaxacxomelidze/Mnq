"""Risk manager: the final authority on every entry. See docs/ARCHITECTURE.md §9.

The risk manager holds state (daily PnL, peak equity, streaks, kill switch) and answers
two questions:
  evaluate(intent, now)  -> may this entry go out, and with how many contracts?
  flatten_required(now)  -> must open positions be closed right now?

It never increases size. It only approves, reduces or vetoes.
"""
from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta

from mnq.config import RiskConfig
from mnq.session import SessionConfig, entry_allowed, must_flatten, trading_day

log = logging.getLogger("mnq.risk")


@dataclass(frozen=True)
class TradeIntent:
    direction: int               # +1 long / -1 short
    contracts: int               # requested by sizing
    risk_per_contract: float     # USD lost per contract if the stop fills (incl. costs)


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
    kill_switch: bool = False
    kill_reason: str = ""
    execution_uncertain: bool = False
    data_stale: bool = False
    day_locked: bool = False
    day_lock_reason: str = ""
    events: list[str] = field(default_factory=list)


class RiskManager:
    def __init__(self, cfg: RiskConfig, session_cfg: SessionConfig = SessionConfig()):
        cfg.validate()
        self.cfg = cfg
        self.session_cfg = session_cfg
        eq = cfg.account_equity
        self.state = RiskState(equity=eq, start_equity=eq, peak_equity=eq, day_start_equity=eq)

    # ------------------------------------------------------------------ derived
    @property
    def daily_pnl(self) -> float:
        return self.state.realized_today + self.state.unrealized

    @property
    def remaining_daily_loss(self) -> float:
        return max(0.0, self.cfg.max_daily_loss + min(0.0, self.daily_pnl))

    @property
    def drawdown_floor(self) -> float:
        base = self.state.peak_equity if self.cfg.trailing_drawdown else self.state.start_equity
        return base - self.cfg.max_drawdown

    @property
    def current_equity(self) -> float:
        return self.state.equity + self.state.unrealized

    @property
    def distance_to_drawdown_floor(self) -> float:
        return max(0.0, self.current_equity - self.drawdown_floor)

    # ------------------------------------------------------------------ events
    def _event(self, msg: str) -> None:
        log.warning(msg)
        self.state.events.append(msg)

    def roll_day(self, now: datetime) -> None:
        d = trading_day(now)
        if self.state.day != d:
            self.state.day = d
            self.state.day_start_equity = self.state.equity
            self.state.realized_today = 0.0
            self.state.day_locked = False
            self.state.day_lock_reason = ""
            # consecutive_losses deliberately carries across days (conservative)

    def engage_kill_switch(self, reason: str) -> None:
        if not self.state.kill_switch:
            self._event(f"KILL SWITCH ENGAGED: {reason}")
        self.state.kill_switch = True
        self.state.kill_reason = reason

    def release_kill_switch(self, operator: str) -> None:
        """Manual only. Refuses while the drawdown limit is breached."""
        if self.current_equity <= self.drawdown_floor:
            raise RuntimeError("cannot release kill switch: account drawdown limit breached")
        self._event(f"kill switch released by {operator}")
        self.state.kill_switch = False
        self.state.kill_reason = ""

    def set_execution_uncertain(self, flag: bool, reason: str = "") -> None:
        if flag and not self.state.execution_uncertain:
            self._event(f"execution state uncertain: {reason}")
        self.state.execution_uncertain = flag

    def set_data_stale(self, flag: bool) -> None:
        self.state.data_stale = flag

    def update_unrealized(self, pnl_usd: float) -> None:
        self.state.unrealized = pnl_usd
        if self.cfg.trailing_drawdown:      # intraday trailing: peak includes open profit
            self.state.peak_equity = max(self.state.peak_equity, self.current_equity)
        self._check_hard_limits()

    def update_position(self, open_positions: int, open_contracts: int) -> None:
        """Feed BROKER-CONFIRMED position counts only."""
        self.state.open_positions = open_positions
        self.state.open_contracts = open_contracts

    def record_closed_trade(self, pnl_usd: float, now: datetime) -> None:
        """Record a BROKER-CONFIRMED closed trade (net of costs)."""
        self.roll_day(now)
        s = self.state
        s.realized_today += pnl_usd
        s.total_realized += pnl_usd
        s.equity += pnl_usd
        s.unrealized = 0.0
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

        if intent.direction not in (1, -1) or intent.contracts < 0 or intent.risk_per_contract <= 0:
            return veto("malformed intent")
        if s.kill_switch:
            return veto(f"kill switch engaged: {s.kill_reason}")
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
            "max_risk_per_trade": math.floor(c.max_risk_per_trade / rpc),
            "remaining_daily_loss": math.floor(self.remaining_daily_loss / rpc),
            "drawdown_distance": math.floor(self.distance_to_drawdown_floor / rpc),
        }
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
            "drawdown_floor": self.drawdown_floor, "distance_to_dd_floor": self.distance_to_drawdown_floor,
            "consecutive_losses": s.consecutive_losses,
            "cooldown_until": s.cooldown_until.isoformat() if s.cooldown_until else None,
            "open_positions": s.open_positions, "open_contracts": s.open_contracts,
            "kill_switch": s.kill_switch, "kill_reason": s.kill_reason,
            "execution_uncertain": s.execution_uncertain, "data_stale": s.data_stale,
            "day_locked": s.day_locked, "day_lock_reason": s.day_lock_reason,
        }
