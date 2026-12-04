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
