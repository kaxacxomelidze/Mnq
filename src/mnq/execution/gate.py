"""Trading-stage gates (spec Phase 13). Stages are passed in order; each needs evidence.

  BACKTEST -> PAPER (SimBroker on live or replayed data) -> LIVE (real broker)

LIVE requires ALL of:
  1. MNQ_MODE=live and the confirmation phrase (Settings.live_allowed)
  2. broker credentials present and a real (non-simulated) broker connected
  3. operator switch enabled at runtime
  4. paper-trading evidence meeting `LiveReadinessCriteria`
If anything is missing the stage is PAPER (or BACKTEST) and the reasons are returned.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from mnq.config import Mode, Settings


class Stage(str, Enum):
    BACKTEST = "BACKTEST"
    PAPER = "PAPER"
    LIVE = "LIVE"


@dataclass(frozen=True)
class LiveReadinessCriteria:
    min_paper_days: int = 20
    min_paper_trades: int = 30
    max_reconcile_mismatches: int = 0
    max_unknown_orders: int = 0
    max_emergency_flattens: int = 0
    require_positive_expectancy_lo: bool = False    # paper samples are small; off by default


@dataclass(frozen=True)
class PaperEvidence:
    days: int
    trades: int
    reconcile_mismatches: int
    unknown_orders: int
    emergency_flattens: int
    expectancy_lo: float | None = None


def live_readiness(ev: PaperEvidence, c: LiveReadinessCriteria = LiveReadinessCriteria()) -> tuple[bool, list[str]]:
    r = []
    if ev.days < c.min_paper_days:
        r.append(f"paper days {ev.days} < {c.min_paper_days}")
    if ev.trades < c.min_paper_trades:
        r.append(f"paper trades {ev.trades} < {c.min_paper_trades}")
    if ev.reconcile_mismatches > c.max_reconcile_mismatches:
        r.append(f"reconciliation mismatches {ev.reconcile_mismatches}")
    if ev.unknown_orders > c.max_unknown_orders:
        r.append(f"unresolved UNKNOWN orders {ev.unknown_orders}")
    if ev.emergency_flattens > c.max_emergency_flattens:
        r.append(f"emergency flattens {ev.emergency_flattens}")
    if c.require_positive_expectancy_lo and not (ev.expectancy_lo is not None and ev.expectancy_lo > 0):
        r.append("paper expectancy lower bound not > 0")
    return not r, r


def resolve_stage(settings: Settings, operator_enabled: bool, broker_is_real: bool, broker_connected: bool,
                  evidence: PaperEvidence | None, criteria: LiveReadinessCriteria = LiveReadinessCriteria()
                  ) -> tuple[Stage, list[str]]:
    if settings.mode is Mode.BACKTEST:
        return Stage.BACKTEST, ["MNQ_MODE=backtest"]
    reasons = []
    if not settings.live_allowed:
        reasons.append("live not enabled (MNQ_MODE=live + confirmation phrase required)")
    if not settings.tradovate.has_credentials:
        reasons.append("no broker credentials")
    if not broker_is_real:
        reasons.append("broker is simulated")
    elif not broker_connected:
        reasons.append("real broker not connected")
    if not operator_enabled:
        reasons.append("operator auto-trading switch is OFF")
    if evidence is None:
        reasons.append("no paper-trading evidence")
    else:
        ok, why = live_readiness(evidence, criteria)
        reasons += why
    return (Stage.PAPER, reasons) if reasons else (Stage.LIVE, ["all live gates passed"])
