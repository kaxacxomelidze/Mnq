import pytest

from mnq.config import LIVE_CONFIRM_PHRASE, ConfigError, Mode, RiskConfig, load_settings


def test_defaults_are_backtest_and_live_blocked():
    s = load_settings({})
    assert s.mode is Mode.BACKTEST
    assert not s.live_allowed


def test_live_requires_confirmation_phrase():
    with pytest.raises(ConfigError):
        load_settings({"MNQ_MODE": "live"})
    s = load_settings({"MNQ_MODE": "live", "MNQ_LIVE_TRADING_CONFIRM": LIVE_CONFIRM_PHRASE,
                       "TRADOVATE_ENV": "live"})
    assert s.live_allowed


def test_unknown_mode_rejected():
    with pytest.raises(ConfigError):
        load_settings({"MNQ_MODE": "LIVEE"})


def test_live_broker_env_needs_live_mode():
    with pytest.raises(ConfigError):
        load_settings({"MNQ_MODE": "paper", "TRADOVATE_ENV": "live"})


def test_full_kelly_rejected():
    with pytest.raises(ConfigError):
        RiskConfig(kelly_fraction=1.0).validate()


def test_secrets_not_in_repr():
    s = load_settings({"TRADOVATE_PASSWORD": "hunter2", "TRADOVATE_SECRET": "abc"})
    assert "hunter2" not in repr(s) and "abc" not in repr(s.tradovate)


def test_bad_number_raises():
    with pytest.raises(ConfigError):
        load_settings({"MNQ_MAX_DAILY_LOSS": "lots"})
