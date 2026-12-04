"""Per-setup statistical evidence: Beta posterior on P(TP first) + R-multiple outcomes.

A setup is (direction, regime, vol bucket, tp_mult, sl_mult). The prior for every setup is
the driftless first-passage probability sl/(tp+sl), under which net EV < 0. Evidence has to
overcome that before the engine will trade. See docs/ARCHITECTURE.md §5.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from mnq.config import CostConfig, StatsConfig
from mnq.instrument import MNQ, Instrument
from mnq.quant.bayes import BetaPosterior
from mnq.quant.expected_value import bracket_economics, ev_from_samples, expected_value


@dataclass(frozen=True, order=True)
class SetupKey:
    direction: int          # +1 long, -1 short
    regime: str
    vol_bucket: str
    tp_mult: float
    sl_mult: float

    def __str__(self) -> str:
        d = "L" if self.direction == 1 else "S"
        return f"{d}|{self.regime}|{self.vol_bucket}|tp{self.tp_mult:g}|sl{self.sl_mult:g}"


@dataclass(frozen=True)
class SetupEstimate:
    key: str
    n: int
    n_eff: float
    p_win: float
    p_win_lo: float
    p_timeout: float
    breakeven_p: float
    prob_p_above_breakeven: float
    ev_usd: float
    ev_lo_usd: float
    ev_lo_beta_usd: float
    ev_lo_samples_usd: float
    alpha_used: float
    net_win_usd: float
    net_loss_usd: float

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SetupStats:
    key: SetupKey
    posterior: BetaPosterior
    r_outcomes: list[float] = field(default_factory=list)     # net PnL / net loss at the time
    timeout_r: list[float] = field(default_factory=list)
    n_timeouts: int = 0

    @property
    def n(self) -> int:
        return len(self.r_outcomes)


class EdgeStore:
    def __init__(self, stats_cfg: StatsConfig, costs: CostConfig, instrument: Instrument = MNQ):
        self.cfg = stats_cfg
        self.costs = costs
        self.instrument = instrument
        self._setups: dict[SetupKey, SetupStats] = {}

    # ------------------------------------------------------------------ updates
    def _get(self, key: SetupKey) -> SetupStats:
        st = self._setups.get(key)
        if st is None:
            prior_p = key.sl_mult / (key.tp_mult + key.sl_mult)
            st = SetupStats(key, BetaPosterior(prior_p, self.cfg.prior_strength, self.cfg.forgetting))
            self._setups[key] = st
        return st

    def record(self, key: SetupKey, label: int, tp_points: float, sl_points: float,
               exit_points: float) -> None:
        """Record one labeled outcome (from research or from a confirmed live/paper trade)."""
        if label not in (-1, 0, 1):
            raise ValueError("label must be -1, 0 or +1")
        econ = bracket_economics(tp_points, sl_points, self.costs, self.instrument)
        st = self._get(key)
        st.posterior.update(1.0 if label == 1 else 0.0)
        if label == 1:
            net = econ.net_win
        elif label == -1:
            net = -econ.net_loss
        else:
            # timeout: closed at market, pay entry slippage again on exit
            net = exit_points * self.instrument.point_value - econ.fixed_cost_usd \
                - self.instrument.ticks_to_points(self.costs.entry_slippage_ticks) * self.instrument.point_value
            st.n_timeouts += 1
            st.timeout_r.append(net / econ.net_loss)
        st.r_outcomes.append(net / econ.net_loss)

    # ------------------------------------------------------------------ queries
    @property
    def n_setups(self) -> int:
        return len(self._setups)

    def keys(self) -> list[SetupKey]:
        return sorted(self._setups)

    def alpha_effective(self) -> float:
        """Bonferroni: every setup with data counts as a hypothesis tested."""
        return self.cfg.alpha / max(1, self.n_setups)

    def estimate(self, key: SetupKey, tp_points: float, sl_points: float,
                 alpha: float | None = None) -> SetupEstimate:
        """Estimate EV for trading this setup NOW with the current bracket size in points."""
        alpha = self.alpha_effective() if alpha is None else alpha
        econ = bracket_economics(tp_points, sl_points, self.costs, self.instrument)
        st = self._setups.get(key)
        if st is None:
            prior_p = key.sl_mult / (key.tp_mult + key.sl_mult)
            post = BetaPosterior(prior_p, self.cfg.prior_strength)
            n, p_to, mean_to_r, r = 0, 0.0, 0.0, np.array([])
        else:
            post = st.posterior
            n = st.n
            p_to = st.n_timeouts / n if n else 0.0
            mean_to_r = float(np.mean(st.timeout_r)) if st.timeout_r else 0.0
            r = np.asarray(st.r_outcomes)

        p_mean = post.mean
        p_lo = post.lower(alpha)
        # timeout pnl in this formula is gross (fixed costs are subtracted inside expected_value)
        to_gross = mean_to_r * econ.net_loss + econ.fixed_cost_usd
        p_to_eff = min(p_to, 1 - p_mean)
        ev = expected_value(p_mean, econ, p_to_eff, to_gross)
        ev_lo_beta = expected_value(p_lo, econ, min(p_to, 1 - p_lo), to_gross)
        if r.size >= 2:
            est = ev_from_samples(r, alpha)
            ev_lo_samples = est.ev_lo * econ.net_loss
        else:
            ev_lo_samples = -math.inf
        return SetupEstimate(
            key=str(key), n=n, n_eff=post.n_eff, p_win=p_mean, p_win_lo=p_lo, p_timeout=p_to,
            breakeven_p=econ.breakeven_p, prob_p_above_breakeven=post.prob_exceeds(econ.breakeven_p),
            ev_usd=ev, ev_lo_usd=min(ev_lo_beta, ev_lo_samples), ev_lo_beta_usd=ev_lo_beta,
            ev_lo_samples_usd=ev_lo_samples, alpha_used=alpha,
            net_win_usd=econ.net_win, net_loss_usd=econ.net_loss,
        )

    def to_records(self) -> list[dict]:
        """Serializable snapshot for the setup_stats table."""
        return [{"setup_key": str(k), "alpha": s.posterior.alpha, "beta": s.posterior.beta,
                 "n_obs": s.n, "n_timeouts": s.n_timeouts} for k, s in sorted(self._setups.items())]
