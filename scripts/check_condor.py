"""Check one MNQ iron condor decision with YOUR numbers (from the broker / TradingView).

Example:
  python scripts/check_condor.py --price 21000 --iv 0.24 --rv 0.17 --ivr 45 \
      --commission 0.75 --slippage 0.5 --max-loss 100 --dte 45

--price       MNQ futures price
--iv          ATM implied volatility (0.24 = 24%), from the option chain
--rv          your forecast of realized volatility for the period (0.17 = 17%)
--ivr         current IV rank 0..100 (from tastytrade/TradingView)
--commission  USD per option contract per side, incl. exchange fees
--slippage    expected fill vs mid, in points, per leg
--max-loss    hard cap per trade, USD
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

from datetime import datetime, timezone

from mnq.config import RiskConfig
from mnq.options.iron_condor import OptionsConfig, decide_condor
from mnq.risk.manager import RiskManager
from mnq.session import OPTIONS_SESSION


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--price", type=float, required=True)
    ap.add_argument("--iv", type=float, required=True)
    ap.add_argument("--rv", type=float, required=True)
    ap.add_argument("--ivr", type=float, required=True)
    ap.add_argument("--dte", type=int, default=45)
    ap.add_argument("--commission", type=float, default=0.75)
    ap.add_argument("--slippage", type=float, default=0.5)
    ap.add_argument("--max-loss", type=float, default=100.0)
    ap.add_argument("--strike-step", type=float, default=10.0)
    ap.add_argument("--short-delta", type=float, default=0.16)
    ap.add_argument("--paths", type=int, default=4000)
    a = ap.parse_args(argv)

    if not (0 < a.iv < 3 and 0 < a.rv < 3):
        print("ERROR: --iv and --rv are decimals, e.g. 0.24 for 24%", file=sys.stderr)
        return 2
    if not 0 <= a.ivr <= 100:
        print("ERROR: --ivr must be 0..100", file=sys.stderr)
        return 2
    # 1-year IV history constructed so that IV rank equals --ivr exactly.
    if a.ivr == 0:
        hist = np.linspace(a.iv, a.iv * 2, 252)
    else:
        lo = a.iv * 0.5
        hist = np.linspace(lo, lo + (a.iv - lo) / (a.ivr / 100), 252)

    cfg = OptionsConfig(commission_per_leg=a.commission, slippage_points_per_leg=a.slippage,
                        max_loss_usd=a.max_loss, strike_step=a.strike_step, short_delta=a.short_delta)
    rm = RiskManager(RiskConfig(max_risk_per_trade=a.max_loss, max_daily_loss=max(300.0, a.max_loss),
                                max_options_loss_in_use=max(300.0, a.max_loss)), OPTIONS_SESSION)
    now = datetime(2026, 1, 6, 16, 0, tzinfo=timezone.utc)   # a normal session time; CLI is analysis only
    d = decide_condor(a.price, a.dte, lambda k: a.iv, hist, a.rv, rm, now, cfg, max_wing_steps=30, n_paths=a.paths)

    print(f"\nDECISION: {d.action}" + (f"  x{d.contracts}" if d.contracts else ""))
    for r in d.reasons:
        print("  -", r)
    if d.candidates:
        print("\n  wing  credit  max_loss  EV@expiry  EV_lo(managed)  win_rate")
        for c in d.candidates:
            print(f"  {c['wing']:4.0f}  {c['credit']:6.2f}  {c['max_loss_usd']:8.2f}  {c['ev_expiry_usd']:9.2f}"
                  f"  {c['ev_managed_lo_usd']:14.2f}  {c['win_rate']:7.1%}")
    if d.stats:
        s, m = d.stats, d.managed
        print(f"\n  POP at expiry {s['pop_expiry']:.1%} | P(max loss) {s['p_max_loss']:.1%} | "
              f"expected move ±{s['expected_move_points']:.0f} pts")
        print(f"  managed: win {m['win_rate']:.1%} (95% CI {m['win_rate_ci'][0]:.1%}-{m['win_rate_ci'][1]:.1%}), "
              f"avg win ${m['avg_win_usd']:.2f}, avg loss ${m['avg_loss_usd']:.2f}, worst ${m['worst_usd']:.2f}")
    print("\nNOTE: model output from the numbers you entered. Not a guarantee.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
