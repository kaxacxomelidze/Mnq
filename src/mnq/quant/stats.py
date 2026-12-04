"""Performance and inference statistics."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats as sps


def wilson_interval(wins: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    """Two-sided Wilson score interval for a binomial proportion."""
    if n <= 0:
        return 0.0, 1.0
    if not 0 <= wins <= n:
        raise ValueError("wins must be in [0, n]")
    z = sps.norm.ppf(1 - alpha / 2)
    p = wins / n
    denom = 1 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def mean_lower_bound(x: np.ndarray, alpha: float = 0.05) -> float:
    """One-sided (1-alpha) Student-t lower bound of the mean."""
    x = np.asarray(x, dtype=float)
    n = x.size
    if n < 2:
        return -math.inf
    s = x.std(ddof=1)
    if s == 0:
        return float(x.mean())
    return float(x.mean() - sps.t.ppf(1 - alpha, n - 1) * s / math.sqrt(n))


def bootstrap_mean_lower_bound(x: np.ndarray, alpha: float = 0.05, n_boot: int = 5000,
                               rng: np.random.Generator | None = None) -> float:
    """Percentile-bootstrap one-sided lower bound of the mean."""
    x = np.asarray(x, dtype=float)
    if x.size < 2:
        return -math.inf
    rng = rng or np.random.default_rng(0)
    idx = rng.integers(0, x.size, size=(n_boot, x.size))
    means = x[idx].mean(axis=1)
    return float(np.quantile(means, alpha))


def max_drawdown(pnl: np.ndarray, start_equity: float = 0.0) -> float:
    """Largest peak-to-trough decline (positive number) of the cumulative equity curve."""
    pnl = np.asarray(pnl, dtype=float)
    if pnl.size == 0:
        return 0.0
    equity = start_equity + np.concatenate([[0.0], np.cumsum(pnl)])
    peak = np.maximum.accumulate(equity)
    return float((peak - equity).max())


def longest_losing_streak(pnl: np.ndarray) -> int:
    best = cur = 0
    for v in np.asarray(pnl, dtype=float):
        cur = cur + 1 if v < 0 else 0
        best = max(best, cur)
    return best


def sharpe(daily_pnl: np.ndarray, periods: int = 252) -> float:
    x = np.asarray(daily_pnl, dtype=float)
    if x.size < 2 or x.std(ddof=1) == 0:
        return 0.0
    return float(x.mean() / x.std(ddof=1) * math.sqrt(periods))


def sortino(daily_pnl: np.ndarray, periods: int = 252) -> float:
    x = np.asarray(daily_pnl, dtype=float)
    if x.size < 2:
        return 0.0
    downside = np.minimum(x, 0.0)
    dd = math.sqrt((downside ** 2).mean())
    if dd == 0:
        return math.inf if x.mean() > 0 else 0.0
    return float(x.mean() / dd * math.sqrt(periods))


@dataclass(frozen=True)
class PerformanceReport:
    n_trades: int
    win_rate: float
    win_rate_ci: tuple[float, float]
    avg_win: float
    avg_loss: float
    profit_factor: float
    expectancy: float
    expectancy_lo: float
    net_profit: float
    max_drawdown: float
    recovery_factor: float
    longest_losing_streak: int
    sharpe: float | None
    sortino: float | None

    def to_dict(self) -> dict:
        return asdict(self)


def performance_report(trade_pnl: np.ndarray, daily_pnl: np.ndarray | None = None,
                       alpha: float = 0.05) -> PerformanceReport:
    x = np.asarray(trade_pnl, dtype=float)
    n = x.size
    wins, losses = x[x > 0], x[x < 0]
    gross_win, gross_loss = wins.sum(), -losses.sum()
    mdd = max_drawdown(x)
    net = float(x.sum())
    return PerformanceReport(
        n_trades=n,
        win_rate=float(wins.size / n) if n else 0.0,
        win_rate_ci=wilson_interval(int(wins.size), n, alpha),
        avg_win=float(wins.mean()) if wins.size else 0.0,
        avg_loss=float(losses.mean()) if losses.size else 0.0,
        profit_factor=float(gross_win / gross_loss) if gross_loss > 0 else (math.inf if gross_win > 0 else 0.0),
        expectancy=float(x.mean()) if n else 0.0,
        expectancy_lo=mean_lower_bound(x, alpha) if n >= 2 else -math.inf,
        net_profit=net,
        max_drawdown=mdd,
        recovery_factor=net / mdd if mdd > 0 else (math.inf if net > 0 else 0.0),
        longest_losing_streak=longest_losing_streak(x),
        sharpe=sharpe(daily_pnl) if daily_pnl is not None else None,
        sortino=sortino(daily_pnl) if daily_pnl is not None else None,
    )
