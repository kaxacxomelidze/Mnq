# MNQ Probability Engine

Probability-based MNQ futures engine: EV, Bayesian win-rate estimation, volatility/regime
statistics, fractional Kelly, Monte Carlo, strict risk management. **Default output: NO TRADE.**

> Status: **Phase 1** (quant core + risk + decision engine + TradingView indicator).
> No broker connection exists yet. Live trading is disabled by default and gated (see docs).

## Docs
- `docs/ARCHITECTURE.md` — architecture, directory layout, DB, Tradovate + TradingView design, backtest, risk spec, roadmap
- `docs/MATH_SPEC.md` — every formula and validation rule
- `db/schema.sql` — PostgreSQL schema
- `docs/VERIFY_KA.md` — შემოწმების სახელმძღვანელო (ქართულად)

## Run (Python 3.11+)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                  # 73 tests
python scripts/demo_controls.py            # negative/positive control on SYNTHETIC data
python scripts/check_condor.py --price 21000 --iv 0.24 --rv 0.17 --ivr 45 --commission 0.75 --slippage 0.25 --max-loss 100
```

## Database (optional in Phase 1)
```bash
cp .env.example .env                       # set POSTGRES_PASSWORD
docker compose up -d db                    # schema loads automatically on first start
```

## TradingView indicator
1. TradingView → Pine Editor → paste `tradingview/mnq_probability_engine.pine` → Save → Add to chart (MNQ1!, 1-minute).
2. Table (top right): regime, volatility, P(TP first) long/short with lower bound, breakeven, EV and EV lower bound per contract, sample count, Kelly.
3. Optional alert: Create Alert → condition "MNQ Probability Engine" → "Any alert() function call". Webhook to the Python engine comes in Phase 5.

Read the table honestly: if `samples < min`, or `EV low ≤ 0`, there is no proven edge.
Every TP/SL setting you try counts as another hypothesis. Raise *Bracket settings you have tried*.

## Modules
| Path | Purpose |
|---|---|
| `src/mnq/quant/expected_value.py` | cost model, EV, EV lower bound |
| `src/mnq/quant/probability.py` | barrier / range / directional probabilities (ABM) |
| `src/mnq/quant/bayes.py` | Beta posterior with forgetting |
| `src/mnq/quant/volatility.py` | ATR, realized, rolling, EWMA, GARCH(1,1), vol buckets |
| `src/mnq/quant/regime.py` | variance ratio, efficiency ratio, Newey-West drift t, regime |
| `src/mnq/quant/kelly.py` | Kelly, fractional Kelly sizing |
| `src/mnq/quant/monte_carlo.py` | iid / block bootstrap MC, ruin, drawdown, streaks |
| `src/mnq/research/labeling.py` | triple-barrier labels |
| `src/mnq/research/edge_store.py` | per-setup evidence, Bonferroni alpha |
| `src/mnq/research/build.py` | build edge store from history (non-overlapping events) |
| `src/mnq/risk/manager.py` | all risk limits, funded rules, kill switch |
| `src/mnq/decision/engine.py` | LONG / SHORT / NO_TRADE / CLOSE_POSITION with explanation |
| `src/mnq/session.py` | Globex session, blackouts, flatten-before-halt |
