"""Run the full pipeline on SYNTHETIC data (no real market data involved).

  Negative control: driftless random walk -> engine must output NO_TRADE.
  Positive control: injected drift        -> engine must find a LONG edge.
Then a Monte Carlo on the positive-control trade outcomes.

Run:  python scripts/demo_controls.py
"""
from collections import Counter
from datetime import timezone

import numpy as np

from mnq.config import RiskConfig, Settings, StatsConfig
from mnq.data.synthetic import synthetic_bars
from mnq.decision.engine import Bars, DecisionEngine, EngineParams
from mnq.quant.monte_carlo import run_monte_carlo
from mnq.research.build import build_edge_store
from mnq.risk.manager import RiskManager

P = EngineParams(vol_rank_window=120, regime_window=60, brackets=((1.0, 1.0), (2.0, 1.0)))
S = Settings(risk=RiskConfig(max_daily_loss=1000, max_risk_per_trade=200, max_drawdown=3000),
             stats=StatsConfig(min_samples=100, forgetting=1.0))


def run(label, drift, seed):
    df = synthetic_bars(n=9000, drift_per_bar=drift, seed=seed)
    store = build_edge_store(df.iloc[:7000], S, P)            # train on first 7000 bars only
    eng = DecisionEngine(S, store, RiskManager(S.risk), P)
    decisions = []
    for i in range(7000, len(df), 7):                          # out-of-sample bars
        w = df.iloc[i - P.min_bars - 5:i + 1]
        ts = w.index[-1].to_pydatetime().astimezone(timezone.utc)
        decisions.append(eng.decide(Bars(ts, w.open.values, w.high.values, w.low.values, w.close.values)))
    print(f"\n=== {label} (drift/bar={drift}) — SYNTHETIC DATA ===")
    print("decisions:", dict(Counter(d.action.value for d in decisions)))
    for d in decisions[:: max(1, len(decisions) // 3)][:3]:
        print(" ", d.action.value, "|", d.reasons[0][:140])
    return store


run("NEGATIVE CONTROL", 0.0, 11)
store = run("POSITIVE CONTROL", 0.00025, 12)
best = max((k for k in store.keys() if k.direction == 1), key=lambda k: len(store._setups[k].r_outcomes))
r = np.asarray(store._setups[best].r_outcomes) * 40.0          # R-multiples at $40 risk
mc = run_monte_carlo(r, n_trades=300, n_paths=5000, dd_threshold=1500)
print(f"\nMonte Carlo on {best} (300 trades, $40 risk/trade):")
for k, v in mc.to_dict().items():
    print(f"  {k:20s} {v}")
