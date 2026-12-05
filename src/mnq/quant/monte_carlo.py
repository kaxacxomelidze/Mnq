"""Bootstrap Monte Carlo of trade sequences. See docs/MATH_SPEC.md §9."""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class MonteCarloResult:
    n_paths: int
    n_trades: int
    method: str
    final_pnl_p05: float
    final_pnl_p50: float
    final_pnl_p95: float
    prob_loss: float
    max_dd_p50: float
    max_dd_p95: float
    max_dd_p99: float
    prob_dd_exceeds: float
    dd_threshold: float
    losing_streak_p50: float
    losing_streak_p95: float
    risk_of_ruin: float
    ruin_level: float

    def to_dict(self) -> dict:
        return asdict(self)


def _stationary_bootstrap_idx(n_src: int, n_paths: int, n_trades: int, mean_block: float,
                              rng: np.random.Generator) -> np.ndarray:
    """Politis-Romano stationary bootstrap indices (circular)."""
    p = 1.0 / mean_block
    idx = np.empty((n_paths, n_trades), dtype=np.int64)
    idx[:, 0] = rng.integers(0, n_src, n_paths)
    new_block = rng.random((n_paths, n_trades)) < p
    starts = rng.integers(0, n_src, (n_paths, n_trades))
    for t in range(1, n_trades):
        idx[:, t] = np.where(new_block[:, t], starts[:, t], (idx[:, t - 1] + 1) % n_src)
    return idx


def _longest_streak(neg: np.ndarray) -> np.ndarray:
    """Longest run of True per row, vectorized over rows."""
    cur = np.zeros(neg.shape[0], dtype=np.int64)
    best = np.zeros_like(cur)
    for t in range(neg.shape[1]):
        cur = np.where(neg[:, t], cur + 1, 0)
        best = np.maximum(best, cur)
    return best


def run_monte_carlo(trade_pnl: np.ndarray, n_trades: int = 500, n_paths: int = 10_000,
                    start_equity: float = 10_000.0, ruin_level: float | None = None,
                    dd_threshold: float = 1_500.0, method: str = "iid", mean_block: float = 5.0,
                    seed: int | None = 42) -> MonteCarloResult:
    """Resample historical per-trade net PnL into synthetic equity paths.

    ruin_level: equity level treated as ruin (default start_equity - dd_threshold, i.e. the
    account-level drawdown limit). A path is ruined if equity touches it at any point.
    """
    x = np.asarray(trade_pnl, dtype=float)
    if x.size < 10:
        raise ValueError("need >= 10 historical trades for a meaningful Monte Carlo")
    if method not in ("iid", "block"):
        raise ValueError("method must be 'iid' or 'block'")
    rng = np.random.default_rng(seed)
    if method == "iid":
        idx = rng.integers(0, x.size, (n_paths, n_trades))
    else:
        idx = _stationary_bootstrap_idx(x.size, n_paths, n_trades, mean_block, rng)
    paths = x[idx]
    equity = start_equity + np.cumsum(paths, axis=1)
    equity = np.concatenate([np.full((n_paths, 1), start_equity), equity], axis=1)
    peak = np.maximum.accumulate(equity, axis=1)
    max_dd = (peak - equity).max(axis=1)
    final = equity[:, -1] - start_equity
    ruin = start_equity - dd_threshold if ruin_level is None else ruin_level
    ruined = (equity <= ruin).any(axis=1)
    streak = _longest_streak(paths < 0)
    return MonteCarloResult(
        n_paths=n_paths, n_trades=n_trades, method=method,
        final_pnl_p05=float(np.quantile(final, 0.05)),
        final_pnl_p50=float(np.quantile(final, 0.50)),
        final_pnl_p95=float(np.quantile(final, 0.95)),
        prob_loss=float((final < 0).mean()),
        max_dd_p50=float(np.quantile(max_dd, 0.50)),
        max_dd_p95=float(np.quantile(max_dd, 0.95)),
        max_dd_p99=float(np.quantile(max_dd, 0.99)),
        prob_dd_exceeds=float((max_dd >= dd_threshold).mean()),
        dd_threshold=dd_threshold,
        losing_streak_p50=float(np.quantile(streak, 0.50)),
        losing_streak_p95=float(np.quantile(streak, 0.95)),
        risk_of_ruin=float(ruined.mean()),
        ruin_level=ruin,
    )


def stress_trades(trade_pnl: np.ndarray, win_rate_drop: float = 0.02, cost_increase_usd: float = 0.0,
                  seed: int | None = 7) -> np.ndarray:
    """Degrade a trade sample: flip a fraction of winners into an average loss, add costs."""
    x = np.asarray(trade_pnl, dtype=float).copy()
    rng = np.random.default_rng(seed)
    wins = np.flatnonzero(x > 0)
    losses = x[x < 0]
    n_flip = int(round(win_rate_drop * x.size))
    if n_flip and wins.size and losses.size:
        flip = rng.choice(wins, size=min(n_flip, wins.size), replace=False)
        x[flip] = losses.mean()
    return x - cost_increase_usd


@dataclass(frozen=True)
class AccountMCResult:
    """Day-level Monte Carlo against funded-account style rules (spec Phase 9)."""
    n_paths: int
    n_days: int
    drawdown_mode: str
    prob_dd_breach: float            # account drawdown floor touched
    prob_daily_loss_breach: float    # at least one day <= -max_daily_loss
    prob_target_before_breach: float | None
    median_days_to_target: float | None
    prob_recovery: float             # among paths with a >= dd_threshold/2 drawdown, share that made a new high
    final_pnl_p05: float
    final_pnl_p50: float
    final_pnl_p95: float

    def to_dict(self) -> dict:
        return asdict(self)


def run_account_mc(daily_pnl: np.ndarray, n_days: int = 60, n_paths: int = 10_000, max_drawdown: float = 1_500.0,
                   max_daily_loss: float = 300.0, drawdown_mode: str = "static",
                   profit_target: float | None = None, method: str = "block", mean_block: float = 3.0,
                   seed: int | None = 42) -> AccountMCResult:
    """Resample DAILY net P/L. Intraday paths are not known from daily data, so the
    intraday-trailing mode is approximated by EOD trailing (optimistic; flagged in the mode name)."""
    x = np.asarray(daily_pnl, dtype=float)
    if x.size < 10:
        raise ValueError("need >= 10 historical days")
    rng = np.random.default_rng(seed)
    idx = (rng.integers(0, x.size, (n_paths, n_days)) if method == "iid"
           else _stationary_bootstrap_idx(x.size, n_paths, n_days, mean_block, rng))
    d = x[idx]
    eq = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(d, axis=1)], axis=1)
    if drawdown_mode == "static":
        floor = np.full_like(eq, -max_drawdown)
        mode = "static"
    else:
        floor = np.maximum.accumulate(eq, axis=1) - max_drawdown
        mode = "eod_trailing" if drawdown_mode == "eod_trailing" else "intraday_trailing~eod(optimistic)"
    breach = eq <= floor
    breach_any = breach.any(axis=1)
    first_breach = np.where(breach_any, breach.argmax(axis=1), n_days + 1)
    day_loss = (d <= -max_daily_loss).any(axis=1)
    p_tgt = med_days = None
    if profit_target is not None:
        hit = eq >= profit_target
        hit_any = hit.any(axis=1)
        first_hit = np.where(hit_any, hit.argmax(axis=1), n_days + 2)
        ok = hit_any & (first_hit < first_breach)
        p_tgt = float(ok.mean())
        med_days = float(np.median(first_hit[ok])) if ok.any() else None
    peak = np.maximum.accumulate(eq, axis=1)
    dd = peak - eq
    deep = dd.max(axis=1) >= max_drawdown / 2
    recovered = np.zeros(n_paths, dtype=bool)
    if deep.any():
        t_deep = (dd >= max_drawdown / 2).argmax(axis=1)
        for k in np.flatnonzero(deep):
            recovered[k] = (eq[k, t_deep[k]:] >= peak[k, t_deep[k]]).any()
    final = eq[:, -1]
    return AccountMCResult(n_paths, n_days, mode, float(breach_any.mean()), float(day_loss.mean()), p_tgt,
                           med_days, float(recovered[deep].mean()) if deep.any() else 1.0,
                           float(np.quantile(final, 0.05)), float(np.quantile(final, 0.5)),
                           float(np.quantile(final, 0.95)))


def stress_grid(trade_pnl: np.ndarray, win_rate_drops=(0.0, 0.02, 0.05), cost_increases=(0.0, 1.0, 2.0),
                **mc_kw) -> list[dict]:
    """Monte Carlo over a grid of degraded samples: where does the strategy stop surviving?"""
    out = []
    for wr in win_rate_drops:
        for ci in cost_increases:
            r = run_monte_carlo(stress_trades(trade_pnl, wr, ci), **mc_kw)
            out.append({"win_rate_drop": wr, "cost_increase_usd": ci, "expectancy": float(
                stress_trades(trade_pnl, wr, ci).mean()), "prob_loss": r.prob_loss,
                "risk_of_ruin": r.risk_of_ruin, "max_dd_p95": r.max_dd_p95})
    return out
