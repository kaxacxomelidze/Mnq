"""Research run on YOUR bar file: validate -> walk-forward calibration -> train/test backtest -> MC.

  python scripts/run_backtest.py data/mnq_1m.csv [--tz UTC] [--timestamp open|close] [--train 0.7]

Refuses to continue if the data quality report fails (override with --force, recorded in output).
Writes a JSON report to data/reports/. Synthetic data is never used here.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mnq.backtest.futures import FuturesBacktester, cost_sensitivity
from mnq.config import load_settings
from mnq.decision.engine import EngineParams
from mnq.data.loader import load_bars
from mnq.quant.monte_carlo import run_account_mc, run_monte_carlo
from mnq.research.build import build_edge_store
from mnq.research.walkforward import walk_forward


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--tz", default="UTC")
    ap.add_argument("--timestamp", default="open", choices=("open", "close"))
    ap.add_argument("--train", type=float, default=0.7)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    settings = load_settings()
    params = EngineParams()
    df, q = load_bars(a.path, a.tz, a.timestamp)
    report: dict = {"generated": datetime.now(timezone.utc).isoformat(), "data_quality": q.to_dict(),
                    "forced": a.force}
    print(json.dumps({k: v for k, v in q.to_dict().items() if k not in ("gaps",)}, indent=1, default=str))
    if not q.quality_ok and not a.force:
        print("DATA QUALITY FAILED: fix the data or rerun with --force (recorded in the report).")
        return 2
    split = int(len(df) * a.train)
    wf = walk_forward(df.iloc[:split], settings, params, train_bars=split // 2, test_bars=max(1000, split // 8))
    report["walk_forward"] = wf.summary()
    store = build_edge_store(df.iloc[:split], settings, params)
    res = FuturesBacktester(settings, store, params).run(df, start=split)
    report["backtest_oos"] = res.metrics
    report["cost_sensitivity"] = cost_sensitivity(df, settings, store, params, start=split)
    pnl = np.array([t.net_usd for t in res.trades])
    if pnl.size >= 10:
        report["monte_carlo"] = run_monte_carlo(pnl, method="block",
                                                dd_threshold=settings.risk.max_drawdown).to_dict()
    eq = res.equity.dropna()
    if len(eq):
        from mnq.session import trading_day
        daily = eq.groupby([trading_day(t.to_pydatetime()) for t in eq.index]).last().diff().dropna().to_numpy()
        if daily.size >= 10:
            report["account_mc"] = run_account_mc(daily, max_drawdown=settings.risk.max_drawdown,
                                                  max_daily_loss=settings.risk.max_daily_loss,
                                                  drawdown_mode=settings.risk.effective_drawdown_mode).to_dict()
    out = Path("data/reports")
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"backtest_{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.json"
    f.write_text(json.dumps(report, indent=1, default=str))
    print(f"OOS trades: {res.metrics['n_trades']}  report: {f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
