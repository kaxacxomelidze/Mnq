"""Beta-Binomial posterior with exponential forgetting toward the prior.

See docs/MATH_SPEC.md §4.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

from scipy.stats import beta as beta_dist


@dataclass
class BetaPosterior:
    prior_p: float
    prior_strength: float = 20.0
    forgetting: float = 1.0          # 1.0 = no forgetting
    alpha: float = 0.0
    beta: float = 0.0

    def __post_init__(self) -> None:
        if not 0 < self.prior_p < 1:
            raise ValueError("prior_p must be in (0, 1)")
        if self.prior_strength <= 0:
            raise ValueError("prior_strength must be > 0")
        if not 0 < self.forgetting <= 1:
            raise ValueError("forgetting must be in (0, 1]")
        if self.alpha == 0 and self.beta == 0:
            self.alpha = self.prior_p * self.prior_strength
            self.beta = (1 - self.prior_p) * self.prior_strength

    @property
    def alpha0(self) -> float:
        return self.prior_p * self.prior_strength

    @property
    def beta0(self) -> float:
        return (1 - self.prior_p) * self.prior_strength

    def update(self, win: bool | float, weight: float = 1.0) -> None:
        """Add one observation. `win` may be fractional in [0, 1] (e.g. soft labels)."""
        w = float(win)
        if not 0 <= w <= 1 or weight < 0:
            raise ValueError("win must be in [0,1], weight >= 0")
        lam = self.forgetting
        self.alpha = lam * self.alpha + (1 - lam) * self.alpha0 + weight * w
        self.beta = lam * self.beta + (1 - lam) * self.beta0 + weight * (1 - w)

    def update_many(self, wins: int, losses: int) -> None:
        """Batch update without forgetting between items (use for initial training)."""
        if wins < 0 or losses < 0:
            raise ValueError("counts must be >= 0")
        self.alpha += wins
        self.beta += losses

    @property
    def mean(self) -> float:
        return self.alpha / (self.alpha + self.beta)

    @property
    def n_eff(self) -> float:
        """Evidence beyond the prior (pseudo-observations excluded)."""
        return max(0.0, self.alpha + self.beta - self.prior_strength)

    def lower(self, alpha: float) -> float:
        """One-sided (1 - alpha) lower credible bound."""
        return float(beta_dist.ppf(alpha, self.alpha, self.beta))

    def upper(self, alpha: float) -> float:
        return float(beta_dist.ppf(1 - alpha, self.alpha, self.beta))

    def interval(self, alpha: float) -> tuple[float, float]:
        return self.lower(alpha / 2), self.upper(alpha / 2)

    def prob_exceeds(self, threshold: float) -> float:
        """Posterior P(p > threshold), e.g. P(p > breakeven)."""
        return float(beta_dist.sf(threshold, self.alpha, self.beta))

    def to_dict(self) -> dict:
        d = asdict(self)
        d.update(mean=self.mean, n_eff=self.n_eff)
        return d
