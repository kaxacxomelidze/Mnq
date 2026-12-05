"""Step 6: options backtest replay on SYNTHETIC chains (tests only)."""
from datetime import timedelta

import pandas as pd
import pytest

from mnq.backtest.options import OptionsBacktester, load_chain_snapshots, natural_debit
from mnq.config import RiskConfig
from mnq.data.synthetic import synthetic_option_chains
from mnq.options.chain import ContractSpec
from mnq.options.iron_condor import OptionsConfig
from mnq.risk.manager import RiskManager
from mnq.session import OPTIONS_SESSION


def rm():
    return RiskManager(RiskConfig(max_risk_per_trade=500, max_daily_loss=2000, max_drawdown=5000,
                                  max_options_loss_in_use=1000, max_consecutive_losses=99), OPTIONS_SESSION)


def test_replay_accounting_and_max_loss():
    chains = synthetic_option_chains(n_days=130, iv0=0.26, rv=0.14, seed=4)
    risk = rm()
    bt = OptionsBacktester(OptionsConfig(max_loss_usd=500, commission_per_leg=0.5), risk, min_iv_history=40,
                           n_paths=400)
    res = bt.run(chains, lambda ts: 0.14)
    assert res.decisions > 0 and res.metrics["max_loss_respected"]
    assert risk.state.total_realized == pytest.approx(sum(t.net_usd for t in res.trades))
    for t in res.trades:
        assert t.exit_reason.split(":")[0] in ("take_profit", "exit_dte", "forced")
        assert t.credit_points > 0
    if res.trades:
        assert res.metrics["exit_reasons"]


def test_no_trades_without_iv_history_or_verified_spec():
    chains = synthetic_option_chains(n_days=30, seed=2)
    res = OptionsBacktester(OptionsConfig(max_loss_usd=500), rm(), min_iv_history=60).run(chains, lambda ts: 0.1)
    assert res.decisions == 0 and not res.trades
    ch2 = synthetic_option_chains(n_days=50, seed=2, spec=ContractSpec())
    res2 = OptionsBacktester(OptionsConfig(max_loss_usd=500), rm(), min_iv_history=10).run(ch2, lambda ts: 0.1)
    assert not res2.trades and any("not verified" in k for k in res2.no_trade_reasons)


def test_load_snapshots_roundtrip(tmp_path):
    ch = synthetic_option_chains(n_days=2, seed=3)
    rows = [{"ts": c.ts, "underlying": c.F, "expiry": q.expiry, "strike": q.strike, "type": "C" if q.is_call else "P",
             "bid": q.bid, "ask": q.ask, "open_interest": q.open_interest, "volume": q.volume}
            for c in ch for q in c.quotes]
    p = tmp_path / "chains.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    loaded = load_chain_snapshots(p, ContractSpec(version="t", verified=True))
    assert len(loaded) == 2 and len(loaded[0].quotes) == len(ch[0].quotes)
    e = loaded[0].expiries()[1]
    ks = loaded[0].strikes(e)
    mid = len(ks) // 2
    strikes = (ks[mid - 4], ks[mid - 2], ks[mid + 2], ks[mid + 4])
    assert natural_debit(loaded[0], e, strikes) == pytest.approx(natural_debit(ch[0], e, strikes))
