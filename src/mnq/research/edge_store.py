"""Per-setup statistical evidence: Beta posterior on P(TP first) + R-multiple outcomes.

A setup is (direction, regime, vol bucket, session, tp_mult, sl_mult). The prior for every
setup is the driftless first-passage probability sl/(tp+sl), under which net EV < 0. Evidence
has to overcome that before the engine will trade. See docs/ARCHITECTURE.md §5, AUDIT.md.

Every estimate carries its provenance: n, effective n (autocorrelation-adjusted), credible
interval, data period, regime, session and model version (spec Phase 3).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from datetime import datetime

import numpy as np

from mnq.config import CostConfig, StatsConfig
from mnq.instrument import MNQ, Instrument
from mnq.quant.bayes import BetaPosterior
from mnq.quant.expected_value import bracket_economics, ev_breakdown, ev_from_samples, expected_value

MODEL_VERSION = "edge-beta-v2"


@dataclass(frozen=True, order=True)
class SetupKey:
    direction: int          # +1 long, -1 short
    regime: str
    vol_bucket: str
    session: str
    tp_mult: float
    sl_mult: float

    def __str__(self) -> str:
        d = "L" if self.direction == 1 else "S"
        return f"{d}|{self.regime}|{self.vol_bucket}|{self.session}|tp{self.tp_mult:g}|sl{self.sl_mult:g}"


class EVState:
    NEGATIVE = "NEGATIVE"                  # point estimate <= 0
    UNCERTAIN = "UNCERTAIN"                # point estimate > 0, lower bound <= min edge
    EVIDENCED = "EVIDENCED_POSITIVE"       # lower bound > min edge with enough samples


@dataclass(frozen=True)
class SetupEstimate:
    key: str
    model_version: str
    n: int
    n_eff: float                  # min(Beta evidence, autocorrelation-adjusted n)
    n_eff_autocorr: float
    data_start: str | None
    data_end: str | None
    p_win: float
    p_win_lo: float
    p_win_ci: tuple[float, float]
    p_loss: float
    p_timeout: float
    ambiguous_pct: float
    breakeven_p: float
    prob_p_above_breakeven: float
    ev_usd: float
    ev_lo_usd: float
    ev_lo_beta_usd: float
    ev_lo_samples_usd: float
    ev_state: str
    alpha_used: float
    net_win_usd: float
    net_loss_usd: float
    bars_to_exit_mean: float
    bars_to_exit_median: float
    mae_p50_points: float
    mae_p90_points: float
    breakdown: dict

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class SetupStats:
    key: SetupKey
    posterior: BetaPosterior
    labels: list[int] = field(default_factory=list)
    r_outcomes: list[float] = field(default_factory=list)      # net PnL / net loss at the time
    timeout_r: list[float] = field(default_factory=list)
    ambiguous: list[bool] = field(default_factory=list)
    bars_held: list[int] = field(default_factory=list)
    mae_r: list[float] = field(default_factory=list)            # MAE / SL distance at the time
    first_ts: datetime | None = None
    last_ts: datetime | None = None

    @property
    def n(self) -> int:
        return len(self.r_outcomes)


class EdgeStore:
    def __init__(self, stats_cfg: StatsConfig, costs: CostConfig, instrument: Instrument = MNQ,
                 model_version: str = MODEL_VERSION):
        self.cfg = stats_cfg
        self.costs = costs
        self.instrument = instrument
        self.model_version = model_version
        self._setups: dict[SetupKey, SetupStats] = {}
        self._sample_cache: dict = {}       # (key, n, alpha) -> EVEstimate in R units (cost-free of bracket size)

    # ------------------------------------------------------------------ updates
    def _get(self, key: SetupKey) -> SetupStats:
        st = self._setups.get(key)
        if st is None:
            prior_p = key.sl_mult / (key.tp_mult + key.sl_mult)
            st = SetupStats(key, BetaPosterior(prior_p, self.cfg.prior_strength, self.cfg.forgetting))
            self._setups[key] = st
        return st

    def record(self, key: SetupKey, label: int, tp_points: float, sl_points: float, exit_points: float,
               ambiguous: bool = False, bars_held: int | None = None, mae_points: float | None = None,
               ts: datetime | None = None, atr_points: float | None = None) -> None:
        """Record one labeled outcome (research, or a broker-confirmed paper/live trade)."""
        if label not in (-1, 0, 1):
            raise ValueError("label must be -1, 0 or +1")
        econ = bracket_economics(tp_points, sl_points, self.costs, self.instrument, atr_points)
        pv = self.instrument.point_value
        st = self._get(key)
        st.posterior.update(1.0 if label == 1 else 0.0)
        if label == 1:
            net = econ.net_win
        elif label == -1:
            # stop slippage on top of the (possibly gapped) stop exit
            net = exit_points * pv - econ.stop_slippage_usd - econ.fixed_cost_usd
        else:
            net = exit_points * pv - econ.market_exit_usd - econ.fixed_cost_usd
            st.timeout_r.append(net / econ.net_loss)
        st.labels.append(label)
        st.r_outcomes.append(net / econ.net_loss)
        st.ambiguous.append(bool(ambiguous))
        if bars_held is not None:
            st.bars_held.append(int(bars_held))
        if mae_points is not None:
            st.mae_r.append(mae_points / sl_points)
        if ts is not None:
            st.first_ts = ts if st.first_ts is None else min(st.first_ts, ts)
            st.last_ts = ts if st.last_ts is None else max(st.last_ts, ts)

    # ------------------------------------------------------------------ queries
    @property
    def n_setups(self) -> int:
        return len(self._setups)

    def keys(self) -> list[SetupKey]:
        return sorted(self._setups)

    def stats(self, key: SetupKey) -> SetupStats | None:
        return self._setups.get(key)

    def alpha_effective(self) -> float:
        """Bonferroni: every setup with data counts as a hypothesis tested."""
        return self.cfg.alpha / max(1, self.n_setups)

    def _window(self, xs: list) -> list:
        """Sample statistics use the same memory as the Beta forgetting (audit F-05)."""
        if self.cfg.forgetting >= 1.0:
            return xs
        w = max(30, int(round(1.0 / (1.0 - self.cfg.forgetting))))
        return xs[-w:]

    def estimate(self, key: SetupKey, tp_points: float, sl_points: float,
                 alpha: float | None = None, atr_points: float | None = None) -> SetupEstimate:
        """Estimate EV for trading this setup NOW with the current bracket size in points."""
        alpha = self.alpha_effective() if alpha is None else alpha
        econ = bracket_economics(tp_points, sl_points, self.costs, self.instrument, atr_points)
        st = self._setups.get(key)
        if st is None:
            prior_p = key.sl_mult / (key.tp_mult + key.sl_mult)
            post = BetaPosterior(prior_p, self.cfg.prior_strength)
            labels, r, to_r, amb, held, mae = [], np.array([]), [], [], [], []
            first = last = None
        else:
            post = st.posterior
            labels = self._window(st.labels)
            r = np.asarray(self._window(st.r_outcomes))
            to_r = [x for x, lab in zip(r, labels) if lab == 0]
            amb, held, mae = self._window(st.ambiguous), self._window(st.bars_held), self._window(st.mae_r)
            first, last = st.first_ts, st.last_ts
        n = len(labels)
        p_to = labels.count(0) / n if n else 0.0
        p_mean = post.mean
        p_lo = post.lower(alpha)
        # time-out P/L (gross of fixed costs, net of the market exit) at today's bracket size
        to_gross = (float(np.mean(to_r)) * econ.net_loss + econ.fixed_cost_usd) if to_r else 0.0
        ev = expected_value(p_mean, econ, min(p_to, 1 - p_mean), to_gross)
        ev_lo_beta = expected_value(p_lo, econ, min(p_to, 1 - p_lo), to_gross)
        if r.size >= 5:
            ck = (key, st.n, alpha)
            est = self._sample_cache.get(ck)
            if est is None:
                est = self._sample_cache[ck] = ev_from_samples(r, alpha)
            ev_lo_samples = est.ev_lo * econ.net_loss
            n_eff_ac = est.n_eff
        else:
            ev_lo_samples, n_eff_ac = -math.inf, float(r.size)
        ev_lo = min(ev_lo_beta, ev_lo_samples)
        n_eff = min(post.n_eff, n_eff_ac)
        if ev <= 0:
            state = EVState.NEGATIVE
        elif ev_lo > self.cfg.min_edge_usd and n_eff >= self.cfg.min_samples:
            state = EVState.EVIDENCED
        else:
            state = EVState.UNCERTAIN
        mae_arr = np.asarray(mae) * sl_points if mae else np.array([])
        return SetupEstimate(
            key=str(key), model_version=self.model_version, n=n, n_eff=n_eff, n_eff_autocorr=n_eff_ac,
            data_start=first.isoformat() if first else None, data_end=last.isoformat() if last else None,
            p_win=p_mean, p_win_lo=p_lo, p_win_ci=post.interval(2 * alpha),
            p_loss=max(0.0, 1 - p_mean - min(p_to, 1 - p_mean)), p_timeout=p_to,
            ambiguous_pct=float(np.mean(amb)) if amb else 0.0,
            breakeven_p=econ.breakeven_p, prob_p_above_breakeven=post.prob_exceeds(econ.breakeven_p),
            ev_usd=ev, ev_lo_usd=ev_lo, ev_lo_beta_usd=ev_lo_beta, ev_lo_samples_usd=ev_lo_samples,
            ev_state=state, alpha_used=alpha, net_win_usd=econ.net_win, net_loss_usd=econ.net_loss,
            bars_to_exit_mean=float(np.mean(held)) if held else math.nan,
            bars_to_exit_median=float(np.median(held)) if held else math.nan,
            mae_p50_points=float(np.quantile(mae_arr, 0.5)) if mae_arr.size else math.nan,
            mae_p90_points=float(np.quantile(mae_arr, 0.9)) if mae_arr.size else math.nan,
            breakdown=ev_breakdown(p_mean, min(p_to, 1 - p_mean), econ, to_gross, ev_lo),
        )

    def to_records(self) -> list[dict]:
        """Serializable snapshot for the setup_stats table."""
        return [{"setup_key": str(k), "model_version": self.model_version, "alpha": s.posterior.alpha,
                 "beta": s.posterior.beta, "n_obs": s.n, "n_timeouts": s.labels.count(0),
                 "n_ambiguous": int(sum(s.ambiguous)),
                 "data_start": s.first_ts.isoformat() if s.first_ts else None,
                 "data_end": s.last_ts.isoformat() if s.last_ts else None}
                for k, s in sorted(self._setups.items())]
