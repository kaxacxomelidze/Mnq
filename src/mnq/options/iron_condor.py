"""Sosnoff-style short iron condor on MNQ options: construction, exact risk, probabilities, EV.

Why an iron condor: it is the defined-risk version of the short strangle. The maximum loss is
known to the dollar BEFORE entry:  max_loss = (wing_width - credit) * multiplier + costs.

Where the edge comes from (and the only place it can come from):
  market credit is priced at IMPLIED vol;  the real outcome is driven by REALIZED vol.
  EV at expiry = credit(at IV) - E_real[payoff of the 4 legs] - costs
  With a lognormal real-world model this expectation is the Black-76 value at sigma_real,
  so EV > 0 essentially requires IV > future realized vol (the volatility risk premium).
We do NOT use the lognormal model for the decision. The real-world model has:
  - fat tails AND negative skew (Hansen skewed-t, audit O-03),
  - stochastic implied vol, mean-reverting, negatively correlated with returns, plus rare
    crash jumps that move price down and IV up together (audit O-04),
  - a STRESSED realized-vol forecast (fixed factor or the HAR forecast's upper band, O-07).
Executable decisions come only from `decide_condor_from_chain` (real bid/ask quotes, O-02).
`decide_condor` prices legs with the model and is ANALYSIS ONLY (pricing="model").
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime
from typing import TYPE_CHECKING, Callable

import numpy as np
from mnq.options import black76 as b76
from mnq.quant.distributions import skewt_pdf, skewt_rvs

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
    tail_skew: float = -0.15               # Hansen lambda (<0 = heavier down tail); FIT to MNQ returns
    vol_stress: float = 1.15               # multiply realized-vol forecast for the decision
    iv_vol_daily: float = 0.05             # sd of daily log-IV changes; calibrate to VXN / chain history
    iv_spot_corr: float = -0.7             # corr(daily return, daily log-IV change)
    iv_mean_reversion: float = 0.05        # per day, pull of log-IV back to its entry level
    jump_prob_per_day: float = 0.004       # ~1 crash-type day per year
    jump_log_return: float = -0.05         # price jump size (log)
    jump_iv_log: float = 0.40              # simultaneous log-IV jump
    rate: float = 0.0                      # risk-free rate for discounting (set from a rate feed)
    mid_improvement: float = 0.0           # fraction of (mid - natural) assumed captured; 0 = natural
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
        if not -1 < self.tail_skew < 1:
            raise ValueError("tail_skew must be in (-1, 1)")
        if not -1 <= self.iv_spot_corr <= 1 or self.iv_vol_daily < 0:
            raise ValueError("invalid IV dynamics")
        if not 0 <= self.mid_improvement <= 1:
            raise ValueError("mid_improvement must be in [0, 1]")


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
def terminal_grid(F: float, T: float, sigma_real: float, df: float, n: int = 6001, skew: float = 0.0):
    """Grid of terminal futures prices and probability weights.

    Log returns are unit-variance skewed-t (Hansen; skew=0 -> Student-t) scaled to
    sigma_real*sqrt(T) (truncated at +-30 sd), then rescaled so that E[F_T] = F (martingale).
    """
    z = np.linspace(-30, 30, n)
    w = skewt_pdf(z, min(df, 1e6), skew) if df < 1e5 else np.exp(-0.5 * z * z)
    w = w / w.sum()
    FT = np.exp(sigma_real * math.sqrt(T) * z)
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
    FT, w = terminal_grid(c.F, c.T, s_stress, cfg.tail_df, skew=cfg.tail_skew)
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
    mc_ci: tuple[float, float]         # Monte Carlo sampling noise ONLY (not model uncertainty)
    avg_win_usd: float
    avg_loss_usd: float
    ev_usd: float
    ev_lo_usd: float
    worst_usd: float
    p_take_profit: float
    p_exit_at_dte: float
    avg_days_held: float
    p_iv_up_20pct: float = 0.0         # share of paths whose IV multiplier exceeded 1.2 at exit
    model_band: tuple[float, float] | None = None   # EV range over realized-vol uncertainty

    def to_dict(self) -> dict:
        return asdict(self)


_IV_MULTS = np.exp(np.linspace(-0.8, 1.6, 25))


def simulate_managed(c: IronCondor, dte: int, iv: IVFunc, sigma_real: float, cfg: OptionsConfig,
                     n_paths: int = 4000, seed: int | None = 1, stress: float | None = None) -> ManagedResult:
    """Monte Carlo of the Sosnoff management rules: take profit at X% of credit, else close at
    exit_dte. Daily skewed-t returns at the stressed realized vol, crash jumps, and stochastic IV
    (log-IV mean-reverting, correlated with returns). The condor is re-marked daily with Black-76
    at the SHOCKED smile iv(K)*exp(x_t). Every close pays exit commissions + slippage.
    """
    from mnq.quant.stats import mean_lower_bound, wilson_interval

    rng = np.random.default_rng(seed)
    hold_days = dte - cfg.exit_dte
    if hold_days < 1:
        raise ValueError("dte must exceed exit_dte")
    stress = cfg.vol_stress if stress is None else stress
    s_day = sigma_real * stress / math.sqrt(365.0)
    z = skewt_rvs(cfg.tail_df, cfg.tail_skew, (n_paths, hold_days), rng)
    jumps = rng.random((n_paths, hold_days)) < cfg.jump_prob_per_day
    logret = s_day * z + jumps * cfg.jump_log_return
    step = np.exp(logret)
    step /= step.mean(axis=0, keepdims=True)  # martingale correction per day: E[F_t+1 | F_t] = F_t
    paths = c.F * np.cumprod(step, axis=1)
    # log-IV multiplier x_t
    rho = cfg.iv_spot_corr
    e_iv = rho * z + math.sqrt(max(0.0, 1 - rho * rho)) * rng.standard_normal((n_paths, hold_days))
    x = np.zeros((n_paths, hold_days))
    prev = np.zeros(n_paths)
    for d in range(hold_days):
        prev = prev - cfg.iv_mean_reversion * prev + cfg.iv_vol_daily * e_iv[:, d] + jumps[:, d] * cfg.jump_iv_log
        x[:, d] = prev
    x = np.clip(x, math.log(_IV_MULTS[0]), math.log(_IV_MULTS[-1]))

    # vectorized Black-76 per leg on a (price x IV-multiplier) grid, then interpolate
    lo, hi = paths.min() * 0.98, paths.max() * 1.02
    grid = np.linspace(lo, hi, 600)
    lm = np.log(_IV_MULTS)
    pnl = np.empty(n_paths)
    days = np.full(n_paths, hold_days, dtype=float)
    tp_hit = np.zeros(n_paths, dtype=bool)
    open_ = np.ones(n_paths, dtype=bool)
    target_value = c.credit_points * (1 - cfg.take_profit)
    slip_pts = 4 * cfg.slippage_points_per_leg
    for d in range(hold_days):
        T_rem = (dte - d - 1) / 365.0
        rows = np.stack([np.interp(paths[:, d], grid, c.value_points(grid, T_rem, lambda k, m=m: iv(k) * m))
                         for m in _IV_MULTS])                              # (n_mult, n_paths)
        j = np.clip(np.searchsorted(lm, x[:, d]) - 1, 0, lm.size - 2)
        f = (x[:, d] - lm[j]) / (lm[j + 1] - lm[j])
        cols = np.arange(n_paths)
        v = rows[j, cols] * (1 - f) + rows[j + 1, cols] * f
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
        mc_ci=wilson_interval(int(wins.sum()), n_paths, cfg.alpha),
        avg_win_usd=float(pnl[wins].mean()) if wins.any() else 0.0,
        avg_loss_usd=float(pnl[~wins].mean()) if (~wins).any() else 0.0,
        ev_usd=float(pnl.mean()),
        ev_lo_usd=mean_lower_bound(pnl, cfg.alpha),
        worst_usd=float(pnl.min()),
        p_take_profit=float(tp_hit.mean()),
        p_exit_at_dte=float(1 - tp_hit.mean()),
        avg_days_held=float(days.mean()),
        p_iv_up_20pct=float((np.exp(x[np.arange(n_paths), (days - 1).astype(int)]) > 1.2).mean()),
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
    pricing: str = "model"                    # "quotes" = executable; "model" = analysis only
    context: dict = field(default_factory=dict)

    @property
    def executable(self) -> bool:
        return self.action == "SELL_IRON_CONDOR" and self.pricing == "quotes"


def _choose(cands: list[IronCondor], header: str, dte: int, iv: IVFunc, sigma: float, risk: "RiskManager",
            now: datetime, cfg: OptionsConfig, n_paths: int, pricing: str, context: dict,
            stress: float | None = None) -> CondorDecision:
    """Shared selection: maximize contracts x EV_lo subject to contracts x max_loss <= cap, require
    managed EV_lo > 0 and stressed expiry EV > 0, then the RiskManager decides (absolute authority)."""
    from mnq.risk.manager import TradeIntent

    cap = min(cfg.max_loss_usd, risk.cfg.max_risk_per_trade)
    atm_iv = iv(cands[0].F)
    s_cfg = cfg if stress is None else replace(cfg, vol_stress=stress)
    evaluated = []
    for c in cands:
        st = condor_stats(c, sigma, atm_iv, s_cfg)
        m = simulate_managed(c, dte, iv, sigma, cfg, n_paths=n_paths, stress=s_cfg.vol_stress)
        evaluated.append((c, st, m, int(cap // c.max_loss_usd)))
    cand_dicts = [{"wing": c.put_width, "credit": c.credit_points, "max_loss_usd": c.max_loss_usd,
                   "contracts_fit": n, "ev_expiry_usd": st.ev_expiry_usd, "ev_managed_lo_usd": m.ev_lo_usd,
                   "total_ev_lo_usd": n * m.ev_lo_usd, "win_rate": m.win_rate} for c, st, m, n in evaluated]
    base = dict(candidates=cand_dicts, pricing=pricing, context=context)
    ok = [e for e in evaluated if e[2].ev_lo_usd > 0 and e[1].ev_expiry_usd > 0 and e[3] >= 1]
    if not ok:
        best = max(evaluated, key=lambda x: x[2].ev_lo_usd)
        return CondorDecision("NO_TRADE", reasons=[header,
                              f"no positive conservative EV (best managed EV_lo=${best[2].ev_lo_usd:.2f}, "
                              f"expiry EV=${best[1].ev_expiry_usd:.2f}) — no volatility edge"], **base)
    c, st, m, n_fit = max(ok, key=lambda x: x[3] * x[2].ev_lo_usd)
    # model-uncertainty band: realized vol 20% lower / higher than forecast
    band = [simulate_managed(c, dte, iv, sigma * k, cfg, n_paths=n_paths, stress=s_cfg.vol_stress).ev_usd
            for k in (0.8, 1.2)]
    m = replace(m, model_band=(min(band), max(band)))
    verdict = risk.evaluate(TradeIntent(1, n_fit, c.max_loss_usd, kind="options"), now)
    if not verdict.approved:
        return CondorDecision("NO_TRADE", condor=c.to_dict(), stats=st.to_dict(), managed=m.to_dict(),
                              reasons=[header, "edge found but risk veto: " + "; ".join(verdict.reasons)],
                              risk_verdict=verdict.to_dict(), **base)
    reasons = [header,
               f"{c.put_long:g}/{c.put_short:g}P – {c.call_short:g}/{c.call_long:g}C, credit {c.credit_points:g} pts",
               f"max loss ${c.max_loss_usd:.2f}/condor x{verdict.contracts} <= cap ${cap:.0f}; "
               f"POP(expiry)={st.pop_expiry:.1%}; managed win rate={m.win_rate:.1%}; EV_lo=${m.ev_lo_usd:.2f}/condor; "
               f"EV if RV ±20%: ${m.model_band[0]:.2f}..${m.model_band[1]:.2f}",
               *verdict.reasons]
    if pricing != "quotes":
        reasons.append("MODEL PRICES: analysis only — not executable without live quotes")
    return CondorDecision("SELL_IRON_CONDOR", verdict.contracts, c.to_dict(), st.to_dict(), m.to_dict(),
                          reasons, risk_verdict=verdict.to_dict(), **base)


def decide_condor(F: float, dte: int, iv: IVFunc, iv_history: np.ndarray, sigma_real_forecast: float,
                  risk: "RiskManager", now: datetime, cfg: OptionsConfig = OptionsConfig(),
                  max_wing_steps: int = 10, n_paths: int = 4000) -> CondorDecision:
    """ANALYSIS ONLY: legs priced with Black-76 from `iv` (pricing="model", never executable)."""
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
        cands.append(c)
    if not cands:
        return CondorDecision("NO_TRADE", reasons=[header, f"no condor with positive credit and max loss <= ${cap:.0f}"])
    return _choose(cands, header, dte, iv, sigma_real_forecast, risk, now, cfg, n_paths, "model", {"ivr": ivr})


# --------------------------------------------------------------------------- decision from live quotes
def _pick_short(chain, expiry, strikes, iv, T, is_call: bool, target: float) -> int | None:
    """Index of the listed strike nearest the money whose |delta| <= target (away from the money)."""
    best = None
    for i, k in enumerate(strikes):
        if (k >= chain.F) != is_call or k == chain.F:
            continue
        d = abs(b76.delta(chain.F, k, T, iv(k), is_call, chain.rate))
        if d <= target and (best is None or abs(k - chain.F) < abs(strikes[best] - chain.F)):
            best = i
    return best


def condor_from_quotes(chain, expiry, kpl: float, kps: float, kcs: float, kcl: float,
                       cfg: OptionsConfig) -> IronCondor:
    """Executable credit: sell shorts at BID, buy longs at ASK (natural), optionally improved
    toward mid by cfg.mid_improvement; floored to the premium tick. Exit slippage = the quoted
    half-spreads (paid again to close)."""
    q = {k: chain.get(expiry, k, call) for k, call in ((kpl, False), (kps, False), (kcs, True), (kcl, True))}
    natural = q[kps].bid + q[kcs].bid - q[kpl].ask - q[kcl].ask
    mid = q[kps].mid + q[kcs].mid - q[kpl].mid - q[kcl].mid
    credit = natural + cfg.mid_improvement * (mid - natural)
    tick = chain.spec.premium_tick
    credit = math.floor(credit / tick + 1e-9) * tick
    half = sum(x.width / 2 for x in q.values())
    legs_cost = 4 * cfg.commission_per_leg
    return IronCondor(F=chain.F, T=chain.T(expiry), put_long=kpl, put_short=kps, call_short=kcs, call_long=kcl,
                      credit_points=credit, entry_costs_usd=legs_cost,
                      exit_costs_usd=legs_cost + half * chain.spec.multiplier, multiplier=chain.spec.multiplier)


def decide_condor_from_chain(chain, now: datetime, iv_history_cm: np.ndarray, rv_forecast,
                             risk: "RiskManager", cfg: OptionsConfig = OptionsConfig(), liquidity=None,
                             max_wing_steps: int = 10, n_paths: int = 3000,
                             allow_unverified_spec: bool = False) -> CondorDecision:
    """EXECUTABLE decision from live quotes.

    iv_history_cm: constant-maturity (30D) ATM IV history built from stored chains.
    rv_forecast:   RVForecast (HAR) — its upper band sets the stress — or a float (fixed stress).
    """
    from mnq.options.chain import LiquidityConfig, constant_maturity_atm_iv, leg_liquidity_issue

    cfg.validate()
    liq = liquidity or LiquidityConfig()
    ctx: dict = {"chain_source": chain.source, "chain_ts": chain.ts.isoformat(), "spec": chain.spec.to_dict()}

    def no(msg: str) -> CondorDecision:
        return CondorDecision("NO_TRADE", reasons=[msg], pricing="quotes", context=ctx)

    if not chain.spec.verified and not allow_unverified_spec:
        return no(f"contract spec '{chain.spec.version}' not verified against the exchange")
    age = chain.age_s(now)
    if age > liq.max_quote_age_s:
        return no(f"quotes stale: {age:.0f}s > {liq.max_quote_age_s:.0f}s")
    expiry = chain.select_expiry(cfg.target_dte, cfg.exit_dte + 1, now)
    if expiry is None:
        return no(f"no listed expiry beyond {cfg.exit_dte + 1} DTE")
    dte = int(math.floor(chain.dte(expiry, now)))
    ctx["expiry"], ctx["dte"] = expiry.isoformat(), dte
    if dte <= cfg.exit_dte:
        return no(f"selected expiry {expiry} has only {dte} DTE")
    try:
        iv = chain.iv_func(expiry, now)
        cm_iv = constant_maturity_atm_iv(chain, now, 30)
    except ValueError as e:
        return no(f"cannot build smile: {e}")
    atm_iv = iv(chain.F)
    ivr = iv_rank(cm_iv, iv_history_cm)
    if hasattr(rv_forecast, "sigma_annual"):
        sigma, stress = rv_forecast.sigma_annual, max(cfg.vol_stress, rv_forecast.stress_factor)
        ctx["rv_forecast"] = rv_forecast.to_dict()
    else:
        sigma, stress = float(rv_forecast), cfg.vol_stress
    ctx.update(atm_iv=atm_iv, cm_iv_30d=cm_iv, ivr=ivr, sigma_real=sigma, stress=stress)
    header = (f"{expiry} ({dte} DTE) IV={atm_iv:.1%} 30D-CM IV={cm_iv:.1%} RV fcst={sigma:.1%} "
              f"(stressed {sigma*stress:.1%}) VRP={atm_iv - sigma:+.1%} IVR={ivr:.0f}")
    if ivr < cfg.min_iv_rank:
        return no(header + f" | IV rank {ivr:.0f} < {cfg.min_iv_rank:.0f}: premium too cheap")
    strikes = chain.strikes(expiry)
    T = chain.T(expiry, now)
    ips = _pick_short(chain, expiry, strikes, iv, T, False, cfg.short_delta)
    ics = _pick_short(chain, expiry, strikes, iv, T, True, cfg.short_delta)
    if ips is None or ics is None:
        return no(header + " | no listed short strike at the target delta")
    cap = min(cfg.max_loss_usd, risk.cfg.max_risk_per_trade)
    cands, issues = [], []
    for ws in range(1, max_wing_steps + 1):
        if ips - ws < 0 or ics + ws >= len(strikes):
            break
        kpl, kps, kcs, kcl = strikes[ips - ws], strikes[ips], strikes[ics], strikes[ics + ws]
        legs = ((kpl, False, False), (kps, False, True), (kcs, True, True), (kcl, True, False))
        bad = [f"{k:g}{'C' if call else 'P'}: {why}" for k, call, short in legs
               if (why := leg_liquidity_issue(chain.get(expiry, k, call), short, liq))]
        if bad:
            issues.extend(bad)
            continue
        c = condor_from_quotes(chain, expiry, kpl, kps, kcs, kcl, cfg)
        if c.credit_points <= 0:
            issues.append(f"wing {ws}: non-positive executable credit {c.credit_points:g}")
            continue
        if c.max_loss_usd > cap:
            break
        cands.append(c)
    if not cands:
        detail = "; ".join(dict.fromkeys(issues))[:400] or "max loss above cap"
        return no(header + f" | no tradable condor within ${cap:.0f}: {detail}")
    # exit slippage in the managed sim = the actual quoted half-spreads
    half_avg = (cands[0].exit_costs_usd - 4 * cfg.commission_per_leg) / chain.spec.multiplier / 4
    sim_cfg = replace(cfg, slippage_points_per_leg=half_avg)
    d = _choose(cands, header, dte, iv, sigma, risk, now, sim_cfg, n_paths, "quotes", ctx, stress=stress)
    d.reasons.append(f"settlement: {chain.spec.settlement} ({chain.spec.exercise_style}); position must be "
                     f"closed by {cfg.exit_dte} DTE — never held into expiry/assignment")
    return d
