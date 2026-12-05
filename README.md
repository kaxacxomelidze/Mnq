# MNQ Probability Engine

Probability-based MNQ futures engine: EV, Bayesian win-rate estimation, volatility/regime
statistics, fractional Kelly, Monte Carlo, strict risk management. **Default output: NO TRADE.**

> Status: audit steps 1–8 implemented (see `docs/AUDIT.md` → *Implementation progress*).
> Research, backtest, paper trading (SimBroker), operator API/dashboard and TradingView webhook work.
> **No real broker adapter and no real market data are included.** Live trading is disabled by default
> and needs every gate in `execution/gate.py`. Everything run on synthetic data is labeled synthetic.

## Docs
- `docs/ARCHITECTURE.md` — architecture, directory layout, DB, Tradovate + TradingView design, backtest, risk spec, roadmap
- `docs/MATH_SPEC.md` — every formula and validation rule
- `db/schema.sql` — PostgreSQL schema
- `docs/VERIFY_KA.md` — შემოწმების სახელმძღვანელო (ქართულად)

## Run (Python 3.11+)
```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest -q                                  # 138 tests
python scripts/demo_controls.py            # negative/positive control on SYNTHETIC data
python scripts/run_backtest.py data/mnq_1m.csv --timestamp open   # YOUR data: validate -> walk-forward -> OOS backtest -> MC
python scripts/check_condor.py --price 21000 --iv 0.24 --rv 0.17 --ivr 45 --commission 0.75 --slippage 0.25 --max-loss 100
```

## Database (optional in Phase 1)
```bash
cp .env.example .env                       # set POSTGRES_PASSWORD
docker compose up -d db                    # schema loads automatically on first start
```

## Operator API, dashboard, TradingView webhook
```bash
pip install -e ".[service]"
export MNQ_OPERATOR_TOKEN=...      # long random string; without it all control buttons are disabled
export MNQ_WEBHOOK_SECRET=...      # same value as the Pine input "Webhook passphrase"; without it the webhook is off
uvicorn --factory mnq.api.app:app_from_env --host 127.0.0.1 --port 8000
```
Dashboard: `http://127.0.0.1:8000/`. Webhook: `POST /webhooks/tradingview` (expose via HTTPS, e.g. a Cloudflare
Tunnel; set `MNQ_WEBHOOK_ENFORCE_IPS=1` to accept only TradingView's published IPs, verify that list first).
A webhook alert is a **candidate**, never an order: duplicates and stale alerts are rejected, and the
engine re-evaluates with its own data and risk limits.

## TradingView indicator
1. TradingView → Pine Editor → paste `tradingview/mnq_probability_engine.pine` → Save → Add to chart (MNQ1!, 1-minute).
2. Table (top right): regime, volatility, P(TP first) long/short with lower bound, breakeven, EV and EV lower bound per contract, sample count, Kelly.
3. Optional alert: Create Alert → condition "MNQ Probability Engine" → "Any alert() function call" → Webhook URL = your server's `/webhooks/tradingview`. Set the indicator input *Webhook passphrase* = `MNQ_WEBHOOK_SECRET`.
4. The script has not been compiled inside TradingView by us: if the Pine editor reports an error, send it back.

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
| `src/mnq/session.py` | Globex session, CME holidays, blackouts, flatten-before-halt |
| `src/mnq/quant/calibration.py` | Brier, log loss, reliability, ECE, calibration slope |
| `src/mnq/research/walkforward.py` | purged/embargoed walk-forward, OOS calibration |
| `src/mnq/research/regime_validation.py` | does the regime predict forward vol / direction |
| `src/mnq/data/loader.py` | load + validate bars, gap ledger, back-adjust |
| `src/mnq/backtest/futures.py` | event-driven futures backtester, cost sensitivity |
| `src/mnq/backtest/options.py` | iron-condor replay on stored chain snapshots |
| `src/mnq/options/` | Black-76/BAW, chain + liquidity + spec, iron condor (quotes-only executable) |
| `src/mnq/quant/rv_forecast.py`, `distributions.py` | HAR-RV forecaster, skewed-t |
| `src/mnq/execution/` | order state machine, SimBroker, execution manager, reconciliation, stage gates |
| `src/mnq/runtime/paper.py` | paper trading loop |
| `src/mnq/api/` | operator API, webhook receiver, dashboard |
