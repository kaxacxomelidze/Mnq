# MNQ Probability Engine — System Architecture

Status: Phase 0 (specification) + Phase 1 (quant core) implemented.
Default mode: `BACKTEST`. Live execution is disabled unless three independent switches are set (see §7).

---

## 1. Design principles

1. **No edge is assumed.** The default output of the system is `NO_TRADE`. A trade needs empirical evidence: a positive lower confidence bound on expected value, after costs, from out-of-sample data.
2. **Risk outranks signal.** The risk manager can veto any decision. The decision engine cannot override the risk manager.
3. **Broker is the source of truth.** Internal state is a cache. Fills, positions and protective orders count only after the broker confirms them.
4. **Uncertainty halts entries.** Unknown execution state means entries stop, the system reconciles, and an operator is alerted.
5. **Everything is traceable.** Every decision stores its inputs, model version, metrics and explanation.
6. **Same code path for backtest, paper and live.** Only the `Broker` and `MarketDataFeed` implementations change.

---

## 2. Component diagram

```
                ┌───────────────────────────────────────────────────────────┐
                │                      FastAPI service                      │
                │  REST (config, controls, history)  +  WebSocket (stream)  │
                └───────────────▲───────────────────────────────▲───────────┘
                                │                               │
 ┌──────────────┐   bars/ticks  │   ┌─────────────────────┐     │   ┌──────────────────┐
 │ MarketData   ├───────────────┼──►│  Feature pipeline   │     │   │ React dashboard  │
 │ Feed         │               │   │ (vol, regime, ATR)  │     └───┤ (TS + Recharts)  │
 │ Tradovate WS │               │   └─────────┬───────────┘         └──────────────────┘
 │ / Replay     │               │             │ FeatureSnapshot
 └──────┬───────┘               │   ┌─────────▼───────────┐   ┌────────────────────┐
        │ validate, dedupe,     │   │  Edge store          │◄──┤ Research / ML      │
        │ gap-detect, persist   │   │  (Bayesian posterior │   │ (labeling, walk-   │
        ▼                       │   │   per setup, PnL     │   │  forward, models)  │
 ┌──────────────┐               │   │   samples)           │   └────────────────────┘
 │ PostgreSQL   │◄──────────────┤   └─────────┬───────────┘
 │ (all state,  │               │             │ SetupEstimate
 │  audit log)  │               │   ┌─────────▼───────────┐
 └──────────────┘               │   │  Decision engine    │  LONG/SHORT/NO_TRADE/CLOSE
        ▲                       │   │  (EV, CI, Kelly)    │  + explanation + metrics
        │                       │   └─────────┬───────────┘
        │                       │             │ TradeIntent
        │                       │   ┌─────────▼───────────┐
        │                       │   │  Risk manager       │  approve / resize / veto
        │                       │   │  (limits, kill sw.) │
        │                       │   └─────────┬───────────┘
        │                       │             │ ApprovedOrder
        │                       │   ┌─────────▼───────────┐   ┌────────────────────┐
        └───────────────────────┴───┤ Execution engine    ├──►│ Broker interface   │
                                    │ (state machine,     │   │  - SimBroker       │
                                    │  reconciliation)    │◄──┤  - TradovateBroker │
                                    └─────────────────────┘   └────────────────────┘
```

Process model: one asyncio event loop per trading process. Market data, decision and execution run as tasks that communicate through bounded `asyncio.Queue`s. The API is a separate process that reads PostgreSQL and talks to the engine over an internal control channel (Postgres `LISTEN/NOTIFY` in v1).

---

## 3. Directory structure

```
mnq-engine/
├── docs/
│   ├── ARCHITECTURE.md          # this file
│   └── MATH_SPEC.md             # formulas, assumptions, validation rules
├── db/
│   └── schema.sql               # PostgreSQL schema (auto-loaded by docker-compose)
├── src/mnq/
│   ├── config.py                # env-based settings, safety defaults
│   ├── instrument.py            # MNQ contract spec, tick rounding, $ conversion
│   ├── quant/                   # pure math, no I/O
│   │   ├── expected_value.py    # EV, cost model, EV confidence bounds
│   │   ├── probability.py       # barrier / range / directional probabilities
│   │   ├── bayes.py             # Beta-Binomial posterior with forgetting
│   │   ├── volatility.py        # ATR, realized, EWMA, GARCH(1,1), vol regime
│   │   ├── regime.py            # trend/range/unstable classification
│   │   ├── kelly.py             # Kelly, fractional Kelly, contract sizing
│   │   ├── monte_carlo.py       # bootstrap MC: drawdown, streaks, ruin
│   │   └── stats.py             # Wilson CI, Sharpe/Sortino, PF, etc.
│   ├── options/                 # Sosnoff-style engine: Black-76, iron condor, VRP EV, management MC
│   ├── research/
│   │   ├── labeling.py          # triple-barrier outcome labels (no look-ahead)
│   │   └── edge_store.py        # per-setup posteriors and PnL samples
│   ├── risk/
│   │   └── manager.py           # limits, funded-account rules, kill switch
│   ├── decision/
│   │   └── engine.py            # central decision engine
│   ├── data/
│   │   └── synthetic.py         # synthetic bars for TESTS ONLY (clearly labeled)
│   ├── broker/                  # Phase 3: Broker ABC, SimBroker, TradovateBroker
│   ├── execution/               # Phase 3: order state machine, reconciliation
│   ├── feed/                    # Phase 2: Tradovate WS feed, replay feed
│   ├── backtest/                # Phase 2: event-driven backtester, walk-forward
│   ├── ml/                      # Phase 4: model zoo vs baseline
│   ├── storage/                 # Phase 2: asyncpg repositories
│   └── api/                     # Phase 5: FastAPI app
├── dashboard/                   # Phase 5: React + TypeScript + Recharts
├── tradingview/
│   └── mnq_probability_engine.pine  # Pine v6 indicator: same math on the TradingView chart
├── tests/                       # pytest, one file per module
├── scripts/
│   └── demo_no_edge.py          # shows the engine refusing to trade a random walk
├── docker-compose.yml
├── pyproject.toml
└── .env.example
```

---

## 4. Data engine (Phase 2)

### 4.1 Sources
| Data | Source | Notes |
|---|---|---|
| Quotes (bid/ask/last) | Tradovate market-data WS `md/subscribeQuote` | Requires a CME market-data subscription on the account |
| DOM | `md/subscribeDOM` | Only if entitled; otherwise the field stays NULL. Never synthesized. |
| Chart / tick history | `md/getChart` (tick or minute bars) | History depth is limited by Tradovate; import longer history from a vendor CSV/Parquet |
| Account, orders, fills, positions | Trading WS `user/syncrequest` + REST | Source of truth for execution |

### 4.2 Pipeline
1. **Ingest:** WS frames are parsed into `Tick`/`Quote`/`Bar` dataclasses and stamped with the exchange timestamp and local receive time (UTC, ns).
2. **Validate:** price on the tick grid (multiple of 0.25), bid ≤ ask, non-negative volume, monotonic timestamps per stream, and a price jump > k·σ flagged (flagged, not dropped).
3. **Gap detection:** expected-bar calendar from the CME Globex session (Sun 18:00 → Fri 17:00 ET, daily 17:00–18:00 halt). Missing bars are recorded in `data_gaps`. A gap inside the feature lookback marks features `stale`, and the decision engine then returns `NO_TRADE`.
4. **Clock sync:** if `local_recv - exchange_ts` exceeds a threshold, raise `clock_skew` and block entries.
5. **Persist:** batch inserts into `bars_1m` / `ticks` (partitioned by month).
6. **Reconnect:** exponential backoff with jitter (0.5s → 30s cap), re-auth on token expiry (renew ~15 min before expiry), resubscribe, then backfill the gap through `getChart`. Heartbeats: Tradovate WS needs `[]` about every 2.5s; a missed server heartbeat for more than 10s means the connection is dead.

---

## 5. Strategy model: "setups", not indicators

The engine never says "this pattern is bullish." It asks one question:

> Given context **C** (regime, volatility bucket, session, direction) and a bracket **B** (TP = a·ATR, SL = b·ATR), what is P(TP before SL), and is EV after costs > 0 with confidence?

- A **setup key** is `(direction, regime, vol_bucket, session_bucket, tp_mult, sl_mult)`.
- **Labels** come from triple-barrier first-passage on historical bars (`research/labeling.py`). If one bar touches both barriers, the label is counted as a **loss** (conservative).
- The **edge store** keeps a Beta posterior on P(win) per key plus the realized $ outcome samples.
- **Prior:** the driftless Brownian-motion first-passage probability `SL/(TP+SL)`, weighted as `n0` pseudo-observations. Under this prior, EV after costs is **negative**. The data has to overcome that.
- **Multiple testing:** with K setup keys evaluated, the one-sided confidence level is Bonferroni-adjusted: α_eff = α / K.

ML (Phase 4) plugs in as an alternative estimator of P(win | features). It is accepted only if it beats the Beta-posterior baseline out of sample on log-loss and Brier score in walk-forward.

---

## 6. Database schema (summary — full DDL in `db/schema.sql`)

| Table | Purpose |
|---|---|
| `instruments` | contract specs, front-month symbol mapping (MNQZ6 → MNQH7 roll) |
| `ticks`, `quotes`, `bars_1m` | market data (partitioned) |
| `data_gaps` | detected missing data intervals |
| `feature_snapshots` | vol, ATR, regime metrics at decision time |
| `model_versions` | model id, type, params hash, training window, OOS metrics |
| `setup_stats` | posterior α/β, n, EV, CI per setup key and model version |
| `decisions` | every decision, including NO_TRADE, with explanation JSON |
| `orders` | every order: client id (idempotency key), broker id, status history |
| `order_events` | append-only broker events (ack, fill, partial, reject, cancel) |
| `fills` | confirmed fills only |
| `positions` | broker-reconciled snapshots |
| `trades` | round trips: entry/exit, PnL gross/net, MAE/MFE |
| `risk_snapshots` | daily PnL, drawdown, limits remaining, kill-switch state |
| `backtest_runs`, `backtest_trades` | run config, metrics, per-trade results |
| `monte_carlo_runs` | MC config and result distribution summary |
| `system_events` | audit log: mode changes, kill switch, reconnects, reconcile diffs |

Traceability chain: `decisions.id → orders.decision_id → fills.order_id → trades.entry_order_id`, and every decision carries `model_version_id` and `feature_snapshot_id`.

---

## 7. Tradovate integration design (Phase 3)

### 7.1 Endpoints
- Demo: `https://demo.tradovateapi.com/v1`, WS `wss://demo.tradovateapi.com/v1/websocket`
- Live: `https://live.tradovateapi.com/v1`, WS `wss://live.tradovateapi.com/v1/websocket`
- Market data WS: `wss://md.tradovateapi.com/v1/websocket` (demo: `md-demo`)
- Auth: `POST /auth/accesstokenrequest` with name, password, appId, appVersion, cid, sec (API key), deviceId. Renew with `/auth/renewaccesstoken`.

> **Dependency:** API access needs a funded Tradovate account with the API add-on and a CME data subscription. Until credentials exist, `SimBroker` and `ReplayFeed` are used, and the system labels itself as such everywhere. It never claims to be connected.

### 7.2 Broker interface (same for Sim and Tradovate)
```python
class Broker(ABC):
    async def connect(self) -> None
    async def place_bracket(self, intent: ApprovedOrder) -> BracketHandle   # entry + OCO stop/limit
    async def cancel(self, order_id: str) -> None
    async def flatten(self, symbol: str) -> None                            # liquidatePosition
    async def positions(self) -> list[BrokerPosition]
    async def working_orders(self) -> list[BrokerOrder]
    def events(self) -> AsyncIterator[BrokerEvent]
```
Tradovate mapping: `order/placeOSO` (entry with bracket) for entry + OCO TP/SL, `order/cancelorder`, `order/liquidatePosition`, `position/list`, `order/list`, user sync WS for events.

### 7.3 Execution state machine (per trade)
```
IDLE → ENTRY_SUBMITTED → ENTRY_WORKING → (PARTIAL)* → FILLED
     → PROTECTION_PENDING → PROTECTED → EXITING → CLOSED
Any state ──timeout / unknown / reject──► UNCERTAIN ──reconcile──► (resolved state) | EMERGENCY_FLATTEN
```
- **Idempotency:** each intent gets a deterministic `cl_ord_id = hash(decision_id)`. Before submitting, check that the id is not already in `orders`, and after a reconnect, query the broker for it. A duplicate never gets submitted twice.
- **Protective verification:** after an entry fill, both the stop and the target must show as `Working` at the broker within `protect_timeout_s` (default 3s). If not, re-submit the stop once. If it still fails, `EMERGENCY_FLATTEN`, kill switch on.
- **Partial fills:** bracket quantity follows filled quantity. The OSO handles this on Tradovate. In sim, child orders are resized on each fill.
- **Reconciliation:** every 15s and after every reconnect, compare broker positions/orders with internal state. Any mismatch sets `execution_uncertain = True`, which blocks entries and writes a `system_events` row with the diff. Unprotected broker positions are protected or flattened.
- **Restart recovery:** on boot, load the last state from the DB, reconcile with the broker before enabling anything, and start with `auto_trading = False`.

### 7.4 Live-trading gate (all must be true)
1. `MNQ_MODE=live`
2. `MNQ_LIVE_TRADING_CONFIRM=I_UNDERSTAND_REAL_MONEY_RISK`
3. Operator enables auto-trading at runtime through the API/dashboard (persisted in `system_events`)

If any one is missing, orders route to `SimBroker`.

### 7.5 TradingView integration

TradingView has **no public API** for reading chart data or placing orders from external code, so the integration uses its three supported routes:

| Direction | Mechanism | Status |
|---|---|---|
| Math on the chart | Pine Script v6 indicator `tradingview/mnq_probability_engine.pine`. It runs the same model (ATR, EWMA, regime, triple-barrier, Beta posterior, EV lower bound, fractional Kelly) causally on chart history | ✅ Phase 1 |
| TradingView → engine | Pine `alert()` sends JSON to a TradingView **webhook** → `POST /webhooks/tradingview` (FastAPI). Needs a paid TradingView plan with webhooks and a public HTTPS URL (e.g. a Cloudflare Tunnel) | Phase 5 |
| Engine → TradingView | Engine places orders through the **Tradovate API**. Tradovate is a native TradingView broker, so the same account's orders and positions appear in the TradingView Trading Panel and on the chart | Phase 3 |

Webhook safety rules:
- Alerts are **untrusted input**. They need a shared passphrase (in the JSON body, because TradingView can't set custom headers), and requests are restricted to TradingView's published source IPs.
- An alert is a *candidate*, never an order. The Python engine recomputes EV, risk and sizing with its own data and can veto.
- Idempotency key = `symbol + bar_time + action`. A duplicate alert is dropped.
- Stale alerts (bar_time older than 2 bars) are rejected.

---

## 8. Backtesting architecture (Phase 2)

- **Event-driven**, using the same `DecisionEngine` and `RiskManager` objects as live. Time advances bar by bar (or tick by tick). The engine at time *t* only sees data with timestamp ≤ *t* (enforced by a `TimeGuard` view over the arrays).
- **Fill model:**
  - Market entry: next bar open (or next tick) + `slippage_ticks` adverse, + half-spread if quotes exist.
  - Stop: triggered at barrier, filled at barrier + `stop_slippage_ticks` adverse. Gap-through fills at the open.
  - Limit TP: filled only if price trades **through** the limit by ≥ 1 tick (queue-position conservatism).
  - Same-bar TP+SL ambiguity: resolved as SL unless tick data proves otherwise.
  - Latency: decisions made at bar close execute at least `latency_ms` later.
  - Partial fills: size > `max_fill_per_bar` (fraction of bar volume) is split across bars.
- **Costs:** commission + exchange + NFA per side per contract (configurable, default $0.62/side for MNQ — check your broker's schedule).
- **Validation:**
  - Walk-forward: rolling train window → frozen model → next test window, repeated. Only concatenated **test** windows are reported.
  - Purging + embargo between train and test (label horizon) to stop label leakage.
  - Final hold-out period untouched until the end of research.
- **Metrics:** win rate, avg win/loss, PF, expectancy, Sharpe/Sortino (daily), max DD, recovery factor, MC risk of ruin, plus *deflated* significance given the number of configurations tried.

---

## 9. Risk management specification

Evaluated in this order. The first hard failure vetoes the trade.

| # | Rule | Default | Action |
|---|---|---|---|
| 1 | Kill switch engaged | off | veto all entries; optional flatten |
| 2 | Execution state uncertain | — | veto entries until reconciled |
| 3 | Data stale / gap in lookback | — | veto entries |
| 4 | Daily realized + unrealized loss ≥ max daily loss | $300 | veto; shut down for the day; flatten |
| 5 | Account drawdown from peak ≥ max DD (static or trailing) | $1,500 | kill switch |
| 6 | Consecutive losses ≥ N | 4 | pause entries for cooldown (30 min) |
| 7 | Open positions ≥ max simultaneous | 1 | veto |
| 8 | Contracts computed > max contracts | 5 | clip |
| 9 | Per-trade $ risk > fixed risk cap | $100 | reduce contracts; veto if 0 |
| 10 | Remaining daily allowance < trade risk | — | reduce / veto |
| 11 | Funded: trailing DD distance < trade risk | — | reduce / veto |
| 12 | Funded: consistency — today's profit ≥ X% of target | 30% | stop for the day |
| 13 | Outside allowed session / near close / news blackout | — | veto |

**Sizing:** `contracts = min( floor(kelly_frac · f* · equity / risk_per_contract), floor(max_risk_$ / risk_per_contract), max_contracts, floor(remaining_daily / risk_per_contract) )`. Here `f*` uses the **lower confidence bound** of p, not the point estimate. Stop distance is volatility-scaled (ATR multiple), so $ risk per contract moves with volatility and size moves the opposite way.

There is **no martingale**. Size never depends on recent losses, except to reduce it.

---

## 10. Roadmap

| Phase | Scope | Exit criteria |
|---|---|---|
| **0** | Architecture, math spec, DB schema | ✅ this document |
| **1** | Quant core: EV, probability, Bayes, vol, regime, Kelly, MC, stats; labeling; edge store; risk manager; decision engine | ✅ unit tests pass; engine refuses to trade a random walk |
| **1b** | Options engine: Black-76, Greeks, IV, iron condor with hard $ max loss, VRP-based EV, managed MC, IV rank | ✅ tests pass |
| **2** | Historical data import (CSV/Parquet + Tradovate getChart), Postgres storage, event-driven backtester, walk-forward, reports | reproducible OOS report on ≥ 2 years of 1-min MNQ/NQ |
| **3** | Broker ABC, SimBroker, Tradovate auth/WS/REST, execution state machine, reconciliation, paper mode on Tradovate **demo** | 4 weeks of demo trading with zero unreconciled states |
| **4** | ML layer (LogReg, RF, GBM, XGBoost) vs Beta baseline, purged CV, model registry | only deploy if OOS log-loss/Brier beat the baseline with significance |
| **5** | FastAPI + WebSocket + React dashboard + controls + TradingView webhook receiver | operator can see and control everything; kill switch tested |
| **6** | Docker hardening, alerting, runbook, live gate | paper results match backtest expectations within MC bands |

Going live is an operator decision after Phase 6, with minimum size. It is never a default.
