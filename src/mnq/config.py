"""Environment-based configuration with safe defaults.

Rules:
- Mode defaults to BACKTEST. An unknown mode is an error, never silently "live".
- Live requires MNQ_MODE=live AND the confirmation phrase. The runtime enable switch
  lives in the execution layer and starts OFF on every boot.
- Secrets are read from the environment only and are never included in repr/logs.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Mapping

LIVE_CONFIRM_PHRASE = "I_UNDERSTAND_REAL_MONEY_RISK"


class Mode(str, Enum):
    BACKTEST = "backtest"
    PAPER = "paper"
    LIVE = "live"


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class CostConfig:
    """Itemized execution costs (audit F-11). Defaults keep the previous total (1 tick entry)."""
    commission_per_side: float = 0.62      # USD per contract per side (broker commission)
    exchange_fee_per_side: float = 0.0     # set if your commission EXCLUDES exchange/clearing/NFA fees
    half_spread_ticks: float = 0.5         # paid when crossing the spread with a market order
    entry_slippage_ticks: float = 0.5      # beyond the spread, market entry
    stop_slippage_ticks: float = 1.0       # stop fills beyond the stop price (minimum)
    stop_slippage_atr_frac: float = 0.0    # extra stop slippage = frac * ATR (calibrate from fills)
    limit_through_ticks: float = 1.0       # a TP limit counts as filled only if traded THROUGH by this


@dataclass(frozen=True)
class RiskConfig:
    account_equity: float = 10_000.0
    max_risk_per_trade: float = 100.0
    max_daily_loss: float = 300.0
    max_drawdown: float = 1_500.0
    trailing_drawdown: bool = False
    max_contracts: int = 5
    max_positions: int = 1
    max_consecutive_losses: int = 4
    cooldown_minutes: int = 30
    kelly_fraction: float = 0.25
    funded_profit_target: float | None = None
    funded_consistency_pct: float | None = None   # e.g. 0.30 = best day must stay < 30% of target
    # drawdown_mode: static | intraday_trailing | eod_trailing  (trailing_drawdown=True => intraday)
    drawdown_mode: str = "static"
    drawdown_lock: float | None = None            # trailing floor stops rising at this equity level
    max_options_loss_in_use: float = 300.0        # sum of max losses of open option structures

    @property
    def effective_drawdown_mode(self) -> str:
        if self.trailing_drawdown and self.drawdown_mode == "static":
            return "intraday_trailing"
        return self.drawdown_mode

    def validate(self) -> None:
        if not 0 < self.kelly_fraction <= 0.5:
            raise ConfigError("kelly_fraction must be in (0, 0.5]; full Kelly is not permitted")
        for name in ("account_equity", "max_risk_per_trade", "max_daily_loss", "max_drawdown"):
            if getattr(self, name) <= 0:
                raise ConfigError(f"{name} must be > 0")
        if self.max_risk_per_trade > self.max_daily_loss:
            raise ConfigError("max_risk_per_trade cannot exceed max_daily_loss")
        if self.max_contracts < 1 or self.max_positions < 1:
            raise ConfigError("max_contracts and max_positions must be >= 1")
        if self.funded_consistency_pct is not None and not 0 < self.funded_consistency_pct <= 1:
            raise ConfigError("funded_consistency_pct must be in (0, 1]")
        if self.drawdown_mode not in ("static", "intraday_trailing", "eod_trailing"):
            raise ConfigError("drawdown_mode must be static | intraday_trailing | eod_trailing")


@dataclass(frozen=True)
class StatsConfig:
    alpha: float = 0.05            # one-sided, before multiple-testing adjustment
    min_samples: int = 100
    prior_strength: float = 20.0   # n0 pseudo-observations at the no-edge prior
    forgetting: float = 0.999      # Bayesian forgetting factor lambda
    min_edge_usd: float = 1.0      # EV lower bound must exceed this (USD per contract), not just 0

    def validate(self) -> None:
        if not 0 < self.alpha < 0.5:
            raise ConfigError("alpha must be in (0, 0.5)")
        if not 0 < self.forgetting <= 1:
            raise ConfigError("forgetting must be in (0, 1]")
        if self.min_samples < 30:
            raise ConfigError("min_samples < 30 is not statistically meaningful")


@dataclass(frozen=True)
class Secret:
    value: str = field(repr=False, default="")

    def __repr__(self) -> str:
        return "Secret(***)" if self.value else "Secret(<unset>)"

    def __bool__(self) -> bool:
        return bool(self.value)


@dataclass(frozen=True)
class TradovateConfig:
    env: str = "demo"
    username: str = ""
    password: Secret = Secret()
    app_id: str = ""
    app_version: str = "1.0"
    cid: str = ""
    secret: Secret = Secret()
    device_id: str = ""

    @property
    def has_credentials(self) -> bool:
        return bool(self.username and self.password and self.cid and self.secret)


@dataclass(frozen=True)
class Settings:
    mode: Mode = Mode.BACKTEST
    live_confirmed: bool = False
    costs: CostConfig = CostConfig()
    risk: RiskConfig = RiskConfig()
    stats: StatsConfig = StatsConfig()
    tradovate: TradovateConfig = TradovateConfig()

    @property
    def live_allowed(self) -> bool:
        """Static half of the live gate. The runtime operator switch is the third gate."""
        return self.mode is Mode.LIVE and self.live_confirmed


def _get(env: Mapping[str, str], key: str, default, cast):
    raw = env.get(key)
    if raw is None or raw.strip() == "":
        return default
    try:
        if cast is bool:
            v = raw.strip().lower()
            if v in ("1", "true", "yes", "on"):
                return True
            if v in ("0", "false", "no", "off"):
                return False
            raise ValueError(raw)
        return cast(raw)
    except ValueError as exc:
        raise ConfigError(f"invalid value for {key}: {raw!r}") from exc


def load_settings(env: Mapping[str, str] | None = None) -> Settings:
    env = os.environ if env is None else env
    mode_raw = env.get("MNQ_MODE", "backtest").strip().lower() or "backtest"
    try:
        mode = Mode(mode_raw)
    except ValueError as exc:
        raise ConfigError(f"MNQ_MODE must be one of {[m.value for m in Mode]}") from exc

    live_confirmed = env.get("MNQ_LIVE_TRADING_CONFIRM", "") == LIVE_CONFIRM_PHRASE
    if mode is Mode.LIVE and not live_confirmed:
        raise ConfigError(
            "MNQ_MODE=live requires MNQ_LIVE_TRADING_CONFIRM=" + LIVE_CONFIRM_PHRASE
        )

    costs = CostConfig(
        commission_per_side=_get(env, "MNQ_COMMISSION_PER_SIDE", 0.62, float),
        exchange_fee_per_side=_get(env, "MNQ_EXCHANGE_FEE_PER_SIDE", 0.0, float),
        half_spread_ticks=_get(env, "MNQ_HALF_SPREAD_TICKS", 0.5, float),
        entry_slippage_ticks=_get(env, "MNQ_ENTRY_SLIPPAGE_TICKS", 0.5, float),
        stop_slippage_ticks=_get(env, "MNQ_STOP_SLIPPAGE_TICKS", 1.0, float),
        stop_slippage_atr_frac=_get(env, "MNQ_STOP_SLIPPAGE_ATR_FRAC", 0.0, float),
        limit_through_ticks=_get(env, "MNQ_LIMIT_THROUGH_TICKS", 1.0, float),
    )
    if min(costs.commission_per_side, costs.exchange_fee_per_side, costs.half_spread_ticks,
           costs.entry_slippage_ticks, costs.stop_slippage_ticks, costs.stop_slippage_atr_frac,
           costs.limit_through_ticks) < 0:
        raise ConfigError("cost parameters must be >= 0")
    risk = RiskConfig(
        account_equity=_get(env, "MNQ_ACCOUNT_EQUITY", 10_000.0, float),
        max_risk_per_trade=_get(env, "MNQ_MAX_RISK_PER_TRADE", 100.0, float),
        max_daily_loss=_get(env, "MNQ_MAX_DAILY_LOSS", 300.0, float),
        max_drawdown=_get(env, "MNQ_MAX_DRAWDOWN", 1_500.0, float),
        trailing_drawdown=_get(env, "MNQ_TRAILING_DRAWDOWN", False, bool),
        max_contracts=_get(env, "MNQ_MAX_CONTRACTS", 5, int),
        max_positions=_get(env, "MNQ_MAX_POSITIONS", 1, int),
        max_consecutive_losses=_get(env, "MNQ_MAX_CONSECUTIVE_LOSSES", 4, int),
        cooldown_minutes=_get(env, "MNQ_COOLDOWN_MINUTES", 30, int),
        kelly_fraction=_get(env, "MNQ_KELLY_FRACTION", 0.25, float),
        funded_profit_target=_get(env, "MNQ_FUNDED_PROFIT_TARGET", None, float),
        funded_consistency_pct=_get(env, "MNQ_FUNDED_CONSISTENCY_PCT", None, float),
        drawdown_mode=env.get("MNQ_DRAWDOWN_MODE", "static") or "static",
        drawdown_lock=_get(env, "MNQ_DRAWDOWN_LOCK", None, float),
        max_options_loss_in_use=_get(env, "MNQ_MAX_OPTIONS_LOSS_IN_USE", 300.0, float),
    )
    stats = StatsConfig(
        alpha=_get(env, "MNQ_CONFIDENCE_ALPHA", 0.05, float),
        min_samples=_get(env, "MNQ_MIN_SAMPLES", 100, int),
        min_edge_usd=_get(env, "MNQ_MIN_EDGE_USD", 1.0, float),
    )
    risk.validate()
    stats.validate()
    tv = TradovateConfig(
        env=env.get("TRADOVATE_ENV", "demo"),
        username=env.get("TRADOVATE_USERNAME", ""),
        password=Secret(env.get("TRADOVATE_PASSWORD", "")),
        app_id=env.get("TRADOVATE_APP_ID", ""),
        app_version=env.get("TRADOVATE_APP_VERSION", "1.0"),
        cid=env.get("TRADOVATE_CID", ""),
        secret=Secret(env.get("TRADOVATE_SECRET", "")),
        device_id=env.get("TRADOVATE_DEVICE_ID", ""),
    )
    if tv.env not in ("demo", "live"):
        raise ConfigError("TRADOVATE_ENV must be 'demo' or 'live'")
    if mode is not Mode.LIVE and tv.env == "live":
        raise ConfigError("TRADOVATE_ENV=live is only allowed when MNQ_MODE=live")
    return Settings(mode=mode, live_confirmed=live_confirmed, costs=costs, risk=risk,
                    stats=stats, tradovate=tv)
