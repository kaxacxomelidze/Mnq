"""Sosnoff-style short iron condor on MNQ options: construction, exact risk, probabilities, EV.

Why an iron condor: it is the defined-risk version of the short strangle. The maximum loss is
known to the dollar BEFORE entry:  max_loss = (wing_width - credit) * multiplier + costs.

Where the edge comes from (and the only place it can come from):
  market credit is priced at IMPLIED vol;  the real outcome is driven by REALIZED vol.
  EV at expiry = credit(at IV) - E_real[payoff of the 4 legs] - costs
  With a lognormal real-world model this expectation is the Black-76 value at sigma_real,
  so EV > 0 essentially requires IV > future realized vol (the volatility risk premium).
We do NOT use the lognormal model for the decision: real returns have fat tails, so the
decision uses a Student-t real-world distribution with a STRESSED vol forecast.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import TYPE_CHECKING, Callable

import numpy as np
from scipy.stats import t as student_t

from mnq.options import black76 as b76

if TYPE_CHECKING:
    from mnq.risk.manager import RiskManager

IVFunc = Callable[[float], float]          # strike -> implied vol (annualized)


@dataclass(frozen=True)
class OptionsConfig:
    multiplier: float = 2.0                # MNQ: $2 per index point
    strike_step: float = 10.0              # listed strike interval; VERIFY against the live chain
    premium_tick: float = 0.25             # VERIFY with exchange/broker
    commission_per_leg: float = 0.75       # USD per option contract per side incl. fees; VERIFY with broker
    slippage_points_per_leg: float = 0.5   # assumed fill vs mid, per leg, per side
    max_loss_usd: float = 100.0            # hard cap per iron condor (per contract)
    short_delta: float = 0.16              # Sosnoff: ~1 standard deviation
    target_dte: int = 45
    exit_dte: int = 21                     # manage at 21 DTE
    take_profit: float = 0.50              # close at 50% of max profit
    min_iv_rank: float = 30.0              # tastytrade convention; must be validated in backtest
    tail_df: float = 4.0                   # Student-t degrees of freedom for real-world returns
    vol_stress: float = 1.15               # multiply realized-vol forecast for the decision
    alpha: float = 0.05

    def validate(self) -> None:
        if not 0 < self.short_delta < 0.5:
            raise ValueError("short_delta must be in (0, 0.5)")
        if self.exit_dte >= self.target_dte:
            raise ValueError("exit_dte must be < target_dte")
        if not 0 < self.take_profit < 1:
            raise ValueError("take_profit must be in (0, 1)")
        if self.tail_df <= 2:
            raise ValueError("tail_df must be > 2 (finite variance)")
        if self.max_loss_usd <= 0:
            raise ValueError("max_loss_usd must be > 0")


@dataclass(frozen=True)
class IronCondor:
    F: float
    T: float
    put_long: float
    put_short: float
    call_short: float
    call_long: float
    credit_points: float           # net credit after entry slippage
    entry_costs_usd: float         # commissions to open
    exit_costs_usd: float          # commissions + slippage to close (if closed before expiry)
    multiplier: float

    @property
    def put_width(self) -> float:
        return self.put_short - self.put_long

    @property
    def call_width(self) -> float:
        return self.call_long - self.call_short

    @property
    def max_profit_usd(self) -> float:
        return self.credit_points * self.multiplier - self.entry_costs_usd

    @property
    def max_loss_usd(self) -> float:
        """Worst case: expiry beyond a long strike, then cost of closing is zero (cash-settled
        at intrinsic) but we still budget exit costs in case we have to close early at max value."""
        w = max(self.put_width, self.call_width)
        return (w - self.credit_points) * self.multiplier + self.entry_costs_usd + self.exit_costs_usd

    @property
    def breakevens(self) -> tuple[float, float]:
        return self.put_short - self.credit_points, self.call_short + self.credit_points

    def payoff_points(self, FT: np.ndarray) -> np.ndarray:
        """Value of the short condor at expiry in points (positive = profit), excl. costs."""
        FT = np.asarray(FT, dtype=float)
        put_spread = np.clip(self.put_short - FT, 0, None) - np.clip(self.put_long - FT, 0, None)
        call_spread = np.clip(FT - self.call_short, 0, None) - np.clip(FT - self.call_long, 0, None)
        return self.credit_points - put_spread - call_spread

    def value_points(self, F: float | np.ndarray, T: float, iv: IVFunc) -> np.ndarray:
        """Mark-to-model cost to buy back the condor (points), sticky-strike IVs."""
        F = np.atleast_1d(np.asarray(F, dtype=float))
        if T <= 0:
            return -(self.payoff_points(F) - self.credit_points)
        return (b76.price_vec(F, self.put_short, T, iv(self.put_short), False)
                - b76.price_vec(F, self.put_long, T, iv(self.put_long), False)
                + b76.price_vec(F, self.call_short, T, iv(self.call_short), True)
                - b76.price_vec(F, self.call_long, T, iv(self.call_long), True))

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(max_profit_usd=self.max_profit_usd, max_loss_usd=self.max_loss_usd,
                 breakevens=self.breakevens)
        return d


# --------------------------------------------------------------------------- real-world model
def _t_scale(df: float) -> float:
    return math.sqrt((df - 2) / df)          # unit-variance Student-t


def terminal_grid(F: float, T: float, sigma_real: float, df: float, n: int = 6001):
    """Grid of terminal futures prices and probability weights.

    Log returns are unit-variance Student-t scaled to sigma_real*sqrt(T) (truncated at +-30 sd),
    then rescaled so that E[F_T] = F (the futures price is a martingale: no drift assumed).
    """
    z = np.linspace(-30, 30, n)
    w = student_t.pdf(z, df)
    w = w / w.sum()
    FT = np.exp(sigma_real * math.sqrt(T) * _t_scale(df) * z)
    FT = F * FT / (FT * w).sum()
    return FT, w


@dataclass(frozen=True)
class CondorStats:
    pop_expiry: float               # P(profit at expiry), real-world model
    p_max_loss: float               # P(expiry beyond a long strike)
    expected_move_points: float     # 1-sd move implied by IV over T
    ev_expiry_usd: float            # held to expiry, real-world stressed model
    ev_expiry_lognormal_usd: float  # same, lognormal at sigma_real (reference only)
    reward_risk: float

    def to_dict(self) -> dict:
        return asdict(self)


def condor_stats(c: IronCondor, sigma_real: float, atm_iv: float, cfg: OptionsConfig) -> CondorStats:
    s_stress = sigma_real * cfg.vol_stress
    FT, w = terminal_grid(c.F, c.T, s_stress, cfg.tail_df)
    pay = c.payoff_points(FT)
    ev_pts = float((pay * w).sum())
    # held to expiry: cash-settled at intrinsic, no exit commissions
    ev_usd = ev_pts * c.multiplier - c.entry_costs_usd
    FTn, wn = terminal_grid(c.F, c.T, sigma_real, 1e6)
    ev_ln = float((c.payoff_points(FTn) * wn).sum()) * c.multiplier - c.entry_costs_usd
    lo_be, hi_be = c.breakevens
    pop = float(w[(FT > lo_be) & (FT < hi_be)].sum())
    pml = float(w[(FT <= c.put_long) | (FT >= c.call_long)].sum())
    return CondorStats(pop, pml, c.F * atm_iv * math.sqrt(c.T), ev_usd, ev_ln,
                       c.max_profit_usd / c.max_loss_usd if c.max_loss_usd > 0 else 0.0)


# --------------------------------------------------------------------------- construction
def build_condor(F: float, dte: int, iv: IVFunc, wing_steps: int, cfg: OptionsConfig) -> IronCondor:
    """Short strikes at ~short_delta (rounded AWAY from the money), wings `wing_steps` strikes out."""
    if wing_steps < 1:
        raise ValueError("wing_steps must be >= 1")
    T = dte / 365.0
    step = cfg.strike_step
    k_ps_raw = b76.strike_for_delta(F, T, iv(F), cfg.short_delta, is_call=False)
    k_cs_raw = b76.strike_for_delta(F, T, iv(F), cfg.short_delta, is_call=True)
    # refine once with the strike's own IV (skew)
    k_ps_raw = b76.strike_for_delta(F, T, iv(k_ps_raw), cfg.short_delta, is_call=False)
    k_cs_raw = b76.strike_for_delta(F, T, iv(k_cs_raw), cfg.short_delta, is_call=True)
    k_ps = math.floor(k_ps_raw / step) * step
    k_cs = math.ceil(k_cs_raw / step) * step
    k_pl, k_cl = k_ps - wing_steps * step, k_cs + wing_steps * step
    mid = (b76.price(F, k_ps, T, iv(k_ps), False) - b76.price(F, k_pl, T, iv(k_pl), False)
           + b76.price(F, k_cs, T, iv(k_cs), True) - b76.price(F, k_cl, T, iv(k_cl), True))
    credit = mid - 4 * cfg.slippage_points_per_leg
    credit = math.floor(credit / cfg.premium_tick) * cfg.premium_tick
    legs_cost = 4 * cfg.commission_per_leg
    return IronCondor(F=F, T=T, put_long=k_pl, put_short=k_ps, call_short=k_cs, call_long=k_cl,
                      credit_points=credit, entry_costs_usd=legs_cost,
                      exit_costs_usd=legs_cost + 4 * cfg.slippage_points_per_leg * cfg.multiplier,
                      multiplier=cfg.multiplier)


# --------------------------------------------------------------------------- management simulation
@dataclass(frozen=True)
class ManagedResult:
    n_paths: int
    win_rate: float
    win_rate_ci: tuple[float, float]
    avg_win_usd: float
    avg_loss_usd: float
    ev_usd: float
    ev_lo_usd: float
    worst_usd: float
    p_take_profit: float
    p_exit_at_dte: float
    avg_days_held: float

    def to_dict(self) -> dict:
        return asdict(self)


def simulate_managed(c: IronCondor, dte: int, iv: IVFunc, sigma_real: float, cfg: OptionsConfig,
                     n_paths: int = 4000, seed: int | None = 1) -> ManagedResult:
    """Monte Carlo of the Sosnoff management rules: take profit at X% of credit, else close at
    exit_dte. Daily Student-t returns at the stressed realized vol; the condor is re-marked daily
    with Black-76 at the entry IVs (sticky strike). Every close pays exit commissions + slippage.
    """
    from mnq.quant.stats import mean_lower_bound, wilson_interval

    rng = np.random.default_rng(seed)
    hold_days = dte - cfg.exit_dte
    if hold_days < 1:
        raise ValueError("dte must exceed exit_dte")
    s_day = sigma_real * cfg.vol_stress / math.sqrt(365.0)
    z = student_t.rvs(cfg.tail_df, size=(n_paths, hold_days), random_state=rng) * _t_scale(cfg.tail_df)
    step = np.exp(s_day * z)
    step /= step.mean()                       # martingale correction: E[F_t+1 | F_t] = F_t
    paths = c.F * np.cumprod(step, axis=1)

    # vectorized Black-76 per leg on a price grid, then interpolate (fast and exact enough)
    lo, hi = paths.min() * 0.98, paths.max() * 1.02
    grid = np.linspace(lo, hi, 800)
    pnl = np.empty(n_paths)
    days = np.full(n_paths, hold_days, dtype=float)
    tp_hit = np.zeros(n_paths, dtype=bool)
    open_ = np.ones(n_paths, dtype=bool)
    target_value = c.credit_points * (1 - cfg.take_profit)
    slip_pts = 4 * cfg.slippage_points_per_leg
    for d in range(hold_days):
        T_rem = (dte - d - 1) / 365.0
        vgrid = c.value_points(grid, T_rem, iv)
        v = np.interp(paths[:, d], grid, vgrid)
        last = d == hold_days - 1
        close = open_ & ((v + slip_pts <= target_value) | last)
        hit = open_ & (v + slip_pts <= target_value)
        pnl[close] = ((c.credit_points - (v[close] + slip_pts)) * c.multiplier
                      - c.entry_costs_usd - 4 * cfg.commission_per_leg)
        days[close] = d + 1
        tp_hit |= hit
        open_ &= ~close
    wins = pnl > 0
    return ManagedResult(
        n_paths=n_paths,
        win_rate=float(wins.mean()),
        win_rate_ci=wilson_interval(int(wins.sum()), n_paths, cfg.alpha),
        avg_win_usd=float(pnl[wins].mean()) if wins.any() else 0.0,
        avg_loss_usd=float(pnl[~wins].mean()) if (~wins).any() else 0.0,
        ev_usd=float(pnl.mean()),
        ev_lo_usd=mean_lower_bound(pnl, cfg.alpha),
        worst_usd=float(pnl.min()),
        p_take_profit=float(tp_hit.mean()),
        p_exit_at_dte=float(1 - tp_hit.mean()),
        avg_days_held=float(days.mean()),
    )


# --------------------------------------------------------------------------- IV rank
def iv_rank(current_iv: float, history: np.ndarray) -> float:
    h = np.asarray(history, dtype=float)
    h = h[~np.isnan(h)]
    if h.size < 20:
        raise ValueError("need >= 20 IV observations")
    lo, hi = h.min(), h.max()
    return 0.0 if hi == lo else float(np.clip((current_iv - lo) / (hi - lo), 0, 1) * 100)


def iv_percentile(current_iv: float, history: np.ndarray) -> float:
    h = np.asarray(history, dtype=float)
    h = h[~np.isnan(h)]
    if h.size < 20:
        raise ValueError("need >= 20 IV observations")
    return float((h < current_iv).mean() * 100)


# --------------------------------------------------------------------------- decision
@dataclass
class CondorDecision:
    action: str                               # SELL_IRON_CONDOR | NO_TRADE
    contracts: int = 0
    condor: dict | None = None
    stats: dict | None = None
    managed: dict | None = None
    reasons: list[str] = field(default_factory=list)
    candidates: list[dict] = field(default_factory=list)
    risk_verdict: dict | None = None


def decide_condor(F: float, dte: int, iv: IVFunc, iv_history: np.ndarray, sigma_real_forecast: float,
                  risk: "RiskManager", now: datetime, cfg: OptionsConfig = OptionsConfig(),
                  max_wing_steps: int = 10, n_paths: int = 4000) -> CondorDecision:
    """Pick the wing width and size that maximize TOTAL conservative EV (contracts x EV_lo),
    subject to contracts x max_loss <= cap, then submit to the RiskManager (absolute authority).

    Trade only if: IV rank >= min, max loss <= cap, managed EV lower bound > 0,
    stressed expiry EV > 0, AND the RiskManager approves.
    """
    from mnq.risk.manager import TradeIntent

    cfg.validate()
    atm_iv = iv(F)
    ivr = iv_rank(atm_iv, iv_history)
    vrp = atm_iv - sigma_real_forecast
    header = (f"IV={atm_iv:.1%} RV forecast={sigma_real_forecast:.1%} (stressed {sigma_real_forecast*cfg.vol_stress:.1%}) "
              f"VRP={vrp:+.1%} IVR={ivr:.0f}")
    if ivr < cfg.min_iv_rank:
        return CondorDecision("NO_TRADE", reasons=[header, f"IV rank {ivr:.0f} < {cfg.min_iv_rank:.0f}: premium too cheap"])
    cap = min(cfg.max_loss_usd, risk.cfg.max_risk_per_trade)

    cands = []
    for ws in range(1, max_wing_steps + 1):
        c = build_condor(F, dte, iv, ws, cfg)
        if c.credit_points <= 0:
            continue
        if c.max_loss_usd > cap:
            break                              # wider wings only increase max loss
        cands.append((c, condor_stats(c, sigma_real_forecast, atm_iv, cfg)))
    if not cands:
        return CondorDecision("NO_TRADE", reasons=[header, f"no condor with positive credit and max loss <= ${cap:.0f}"])

    evaluated = []
    for c, st in cands:
        m = simulate_managed(c, dte, iv, sigma_real_forecast, cfg, n_paths=n_paths)
        n_fit = int(cap // c.max_loss_usd)
        evaluated.append((c, st, m, n_fit))
    cand_dicts = [{"wing": c.put_width, "credit": c.credit_points, "max_loss_usd": c.max_loss_usd,
                   "contracts_fit": n, "ev_expiry_usd": st.ev_expiry_usd, "ev_managed_lo_usd": m.ev_lo_usd,
                   "total_ev_lo_usd": n * m.ev_lo_usd, "win_rate": m.win_rate} for c, st, m, n in evaluated]
    ok = [e for e in evaluated if e[2].ev_lo_usd > 0 and e[1].ev_expiry_usd > 0 and e[3] >= 1]
    if not ok:
        best = max(evaluated, key=lambda x: x[2].ev_lo_usd)
        return CondorDecision("NO_TRADE", reasons=[header,
                              f"no positive conservative EV (best managed EV_lo=${best[2].ev_lo_usd:.2f}, "
                              f"expiry EV=${best[1].ev_expiry_usd:.2f}) — no volatility edge"],
                              candidates=cand_dicts)
    c, st, m, n_fit = max(ok, key=lambda x: x[3] * x[2].ev_lo_usd)
    verdict = risk.evaluate(TradeIntent(1, n_fit, c.max_loss_usd, kind="options"), now)
    if not verdict.approved:
        return CondorDecision("NO_TRADE", condor=c.to_dict(), stats=st.to_dict(), managed=m.to_dict(),
                              reasons=[header, "edge found but risk veto: " + "; ".join(verdict.reasons)],
                              candidates=cand_dicts, risk_verdict=verdict.to_dict())
    reasons = [header,
               f"{c.put_long:g}/{c.put_short:g}P – {c.call_short:g}/{c.call_long:g}C, credit {c.credit_points:g} pts",
               f"max loss ${c.max_loss_usd:.2f}/condor x{verdict.contracts} <= cap ${cap:.0f}; "
               f"POP(expiry)={st.pop_expiry:.1%}; managed win rate={m.win_rate:.1%}; EV_lo=${m.ev_lo_usd:.2f}/condor",
               *verdict.reasons]
    return CondorDecision("SELL_IRON_CONDOR", verdict.contracts, c.to_dict(), st.to_dict(), m.to_dict(),
                          reasons, cand_dicts, verdict.to_dict())
