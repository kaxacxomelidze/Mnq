# Audit Report — MNQ Probability Engine (commit 5501ec1)

Scope: the whole repository, read against the 2026-12 audit specification. All 73 tests passing was **not** taken as evidence of correctness. Each finding was checked in the code. Where a finding is quantitative, it was measured (e.g. F-07).

Severity: **Critical** = could lose money or invalidate every result. **High** = materially biases decisions or blocks safe operation. **Medium** = weakens validity or robustness. **Low** = hygiene / precision.

**Bottom line:** the formulas themselves are correct. The weaknesses are in four areas:
1. Execution realism (fills assumed too easily).
2. Options model realism (no skew, no volatility expansion, model prices used as quotes).
3. Statistical dependence and calibration.
4. Missing operational layers (persistence, data, broker, backtester).

**Nothing has been validated on real market data yet.** That is the single largest gap.

---

## 1. Findings

### A. Mathematics and statistics

| ID | Sev | File · function | Problem | Why it matters | Correction | New test |
|---|---|---|---|---|---|---|
| F-01 | **High** | `research/labeling.py · triple_barrier` | TP counted as hit when the high **touches** the limit (`hh >= entry+tp`). A resting limit fills only if price trades **through** it (or the queue clears). | P(TP first) biased **upward**, and that is the exact quantity the edge decision rests on. | Require `hh >= tp + 1 tick` (configurable `tp_trade_through_ticks`, default 1). Treat touch-without-through as not filled. | Bar with high == TP exactly → not a win. Bar with high == TP + 1 tick → win. |
| F-02 | **High** | `labeling.py · triple_barrier` | Same-bar TP+SL resolves to SL (conservative), but the result is **not flagged as uncertain**, and there is no tick-data path. | Spec requires marking ambiguous labels. The rate of ambiguous bars should be reported; if high, 1-min bars are too coarse for the bracket. | Add `ambiguous` boolean array. Edge store tracks the ambiguous count. Report % ambiguous per setup. Optional tick-resolution resolver when tick data exists. | Ambiguous bar → label −1 and `ambiguous=True`. Resolver with ticks picks the true first touch. |
| F-03 | **High** | `research/edge_store.py · estimate`, `quant/stats.py · mean_lower_bound / bootstrap_mean_lower_bound` | EV lower bounds assume **i.i.d.** trades. Events are non-overlapping, but outcomes cluster by regime and volatility (serial dependence). | Confidence bounds too narrow → overconfident "edge". | Replace the i.i.d. bootstrap with a **stationary block bootstrap** (block length from the autocorrelation of outcomes). Use the HAC (Newey-West) SE for the t-bound. Take the min of both. Report `n_eff` from the autocorrelation: `n/(1+2Σρ_k)`. | AR(1)-correlated outcomes with ρ=0.5 → block bound wider than the i.i.d. bound, and `n_eff` ≈ n/3. |
| F-04 | **High** | *missing* | **No probability calibration**: no Brier score, log loss, reliability curve or ECE. | A "70%" estimate is meaningless until we show it wins ~70% out of sample. | New `quant/calibration.py`: Brier, log loss, reliability bins with Wilson CI, ECE. Walk-forward reports predicted vs observed per bin. | Perfectly calibrated synthetic forecasts → ECE ≈ 0. Overconfident forecasts → ECE > 0 and log loss worse. |
| F-05 | Medium | `edge_store.py` | Beta posterior uses **forgetting** (λ=0.999), but the sample-based EV uses **all** outcomes equally. The two estimators describe different windows. | Inconsistent evidence. The min() of the two bounds mixes epochs. | Apply the same exponential weights to the R-outcomes (weighted mean/variance, Kish effective n). | Old regime outcomes followed by new ones → both estimators move together. |
| F-06 | Medium | `decision/engine.py · decide` | The best candidate is chosen by `max(EV_lo)` over up to 8 setups. Bonferroni guards the *test*, but selecting the max still produces a **winner's-curse** bias in the reported EV. | The reported EV of the chosen setup is optimistic. | Report EV from a held-out fold (walk-forward). Shrink the reported EV toward the prior by the selection count. Log all candidates (already done). | Many null setups → the selected setup's out-of-sample EV ≈ 0, while in-sample is > 0 (documented, not asserted as a bug). |
| F-07 | Medium | `decision/engine.py · compute_features` vs `research/build.py · historical_features` | **Train/serve skew.** Live features are recomputed from a trailing window; research features come from full history. **Measured:** ATR matches (1e-14), but the vol percentile differs by up to **0.021**, and **1 in 20** bars landed in a different vol bucket. | Setup keys at decision time can differ from the keys the evidence was collected under. | One incremental `FeaturePipeline` used by both research and live. | Parity test: pipeline output identical (to 1e-9) for research vs live over 2,000 bars. |
| F-08 | Medium | `quant/regime.py · classify_regime` | Thresholds (|t|>2.5, z*>1.96, ER<0.2, vov>3) are conventional and **never validated**. No HIGH/LOW_VOL states and no change-point detection. Regime predictive power is not measured. | Spec requires that the regime predicts subsequent behaviour; otherwise it is noise added to the setup keys (and dilutes samples). | Add the states from the spec. Add a CUSUM/likelihood change-point flag. New `regime_validation`: future realized vol, autocorrelation and TP-first rate conditional on regime, with CIs; regimes that don't separate outcomes get merged. | On a synthetic regime-switching series, the classifier recovers the states with known accuracy. |
| F-09 | Medium | `edge_store.SetupKey` | Missing conditioning on **time of day / session** (RTH open, midday, ETH) and on **scheduled events** (CPI, FOMC, NFP). | Intraday MNQ behaviour is strongly session-dependent. Event bars have different distributions. | Add `session_bucket` to the key (with K-adjusted alpha). Event blackout from a versioned calendar file; no trade without a valid calendar. | Key contains the session; event window → NO_TRADE with reason. |
| F-10 | Medium | `decision/engine.py` | No "expected time to TP/SL" output, and P(adverse excursion) is not reported per decision. | Spec Phase 2 output list. | Track `bars_held` per outcome in the edge store. Report the mean/median and the MAE distribution. | Values present and consistent with labels. |
| F-11 | Low | `quant/expected_value.py · bracket_economics` | Spread, commission, exchange fee and slippage are folded into 2 numbers. Spec requires a line-item display. Stop slippage is a constant (not volatility-dependent). | Transparency. Stops slip more in fast markets. | `CostModel` with explicit items. Slippage = max(config, k·σ_tick) with k configurable. Decision shows each item. | Itemized costs sum to the total. Higher σ → higher stop slippage. |
| F-12 | Low | Pine indicator | Variance-ratio z uses the homoskedastic approximation (Python uses robust z*). | Chart and engine can disagree on regime. | Port the robust θ to Pine, or label the chart regime "approximate". | Manual: compare with the Python output on the same CSV. |

### B. Options engine

| ID | Sev | File · function | Problem | Why it matters | Correction | New test |
|---|---|---|---|---|---|---|
| O-01 | **Critical** | `options/iron_condor.py · decide_condor` | Sizes contracts with `cap // max_loss` and **never calls the RiskManager**: no kill switch, daily loss, drawdown, consecutive-loss or open-position checks. | The risk manager's "absolute authority" is bypassed for the options book. | Options decisions go through `RiskManager.evaluate` with `risk_per_contract = max_loss`. Extend the risk manager with options exposure (max loss in use, net delta/vega). | Kill switch on → options NO_TRADE. Remaining daily allowance $50 with max loss $90 → veto. |
| O-02 | **High** | `build_condor` | Credit is computed from **Black-76 model prices** (IV function). Spec: model prices are never executable. | EV can be fabricated by the model itself. | Decision input = **live chain quotes** (bid/ask per leg, OI, volume). Credit = executable natural/mid-minus-haircut from real quotes. Model prices only for marking and sanity checks. Refuse to decide without quotes. | Missing quotes → NO_TRADE "no executable quotes". Credit equals the quote-based calculation. |
| O-03 | **High** | `condor_stats`, `simulate_managed` | Real-world returns are **symmetric** Student-t. Index returns have **negative skew**, and vol rises when price falls. | Put-side losses are underestimated, which flatters short premium. | Skewed-t (Hansen) or an empirical bootstrap of historical MNQ/NDX returns, scaled to the forecast vol. | Skewed model → P(put side breach) > P(call side breach) at equal deltas. |
| O-04 | **High** | `simulate_managed` | Re-marks at **entry IV (sticky strike)**: no IV expansion and no spot-vol correlation. Short vega is effectively unmodeled. | Real condor losses before expiry are driven by IV spikes (e.g. 2018, 2020). | Stochastic IV: daily log-IV shocks correlated with returns (ρ≈−0.7, configurable), mean-reverting, plus jump scenarios. Marks use the shocked IV per strike (with skew). | IV shock +10 points at constant price → mark-to-market loss ≈ −vega·Δσ. |
| O-05 | **High** | `iron_condor.py` (docstrings, max-loss logic) | Assumes **cash settlement at intrinsic**. MNQ options are options **on the futures contract**. Exercise into futures, and exercise style (American vs European by series) must be verified. | Pin risk / an unintended futures position after expiry. The max-loss accounting may be wrong for exercised legs. | Versioned `ContractSpec` (product, multiplier, tick, exercise style, settlement, expirations) from official CME specs. Rule: always close or roll before the last trading day; never hold through expiry. | Spec loader rejects unknown products. The engine forces exit at ≥ N days before expiry. |
| O-06 | **High** | *missing* | No liquidity filters (OI, volume, max bid/ask width), no listed-expiration check, no IV term structure. | It can "choose" an expiration or strike that doesn't trade. | Filters from config; choose an expiration from the listed chain nearest the target DTE; term-structure slope recorded. | Illiquid chain → NO_TRADE with the exact failing filter. |
| O-07 | **High** | `decide_condor` input `sigma_real_forecast` | The realized-vol forecast is a free **user input** (or backward HV). No validated forecaster. | The VRP edge = IV − forecast RV. A biased forecast creates or destroys the edge. | HAR-RV (Corsi) + GARCH forecast over the option horizon, validated out of sample (QLIKE / MSE). Forecast uncertainty feeds the stress factor (no fixed 1.15). | Forecaster beats naive HV on simulated GARCH data (QLIKE). |
| O-08 | Medium | `decide_condor` | Wing choice maximizes **EV_lo per condor**, but sizing then multiplies contracts. The objective should be **EV_lo per $ of max loss** at the chosen size. | Wrong optimum when several narrow condors fit the cap. | Optimize `contracts × EV_lo` subject to `contracts × max_loss ≤ budget`. | Constructed case where 3 narrow condors beat 1 wide condor. |
| O-09 | Medium | `simulate_managed` → `ManagedResult.win_rate_ci` | The Wilson CI on MC paths reflects only **simulation noise**, not parameter/model uncertainty, yet it is labeled "95% CI". | Misleading precision. | Rename to `mc_ci`. Add a model-uncertainty band by re-running over the forecast-vol posterior / bootstrap. | Field naming; band wider than mc_ci. |
| O-10 | Medium | `iv_rank` | IV history must be **constant-maturity** (e.g. 30-day ATM). Mixing expirations distorts IVR. The CLI synthesizes history. | IVR thresholds become meaningless. | IV history from stored chains, interpolated to 30D constant maturity. The CLI flags synthesized history in its output. | Interpolation test on two expiries. |
| O-11 | Low | `black76` | r=0 by default, and European pricing for possibly American options. | ~0.5% premium error at 45 DTE and 4% rates; small early-exercise premium. | r from the config/rate feed; BAW approximation if a series is American. | Price with r>0 matches the closed form; BAW ≥ European. |

### C. Risk management

| ID | Sev | File · function | Problem | Why it matters | Correction | New test |
|---|---|---|---|---|---|---|
| R-01 | **Critical** | `risk/manager.py` | **No persistence.** A restart resets daily P/L, consecutive losses, cooldown, peak equity, day lock, and the kill switch. | Spec: a restart must not reset limits. A crash/restart loop could bypass the daily loss limit. | `RiskStateStore` (SQLite now, Postgres later): write-ahead on every change; load on boot; **refuse to start** if the state file is corrupt or missing in non-backtest mode (until the operator confirms). | Record losses → new RiskManager from the store → still locked/cooldown. Corrupt store → start refused. |
| R-02 | **High** | `RiskManager` | Equity is from config, never **reconciled with the broker** account. "Account state unknown" has no explicit flag. | Limits computed on the wrong equity. | `account_state_known` flag, set only after a broker sync. Entries vetoed until it is set. Equity from broker. | Unknown state → veto. |
| R-03 | Medium | `roll_day`, `flatten_required`, `update_unrealized` | The day roll happens only in `evaluate`/`record_closed_trade`. After midnight-ET rollover, `flatten_required` may use the previous day's P/L. | A stale day lock can force-flatten or block. | Call `roll_day(now)` in every public method; a time-driven `on_clock(now)`. | Loss on day D, query flatten on D+1 → False. |
| R-04 | Medium | `RiskManager` | Funded rules incomplete: no **EOD trailing** drawdown, no trailing lock at the starting balance, no trading-day count, no restricted periods. The consistency rule is one firm's variant. | Funded accounts are lost on rule technicalities. | `FundedRules` profile object (intraday-trailing / EOD-trailing / static, lock level, consistency formula, min days, blackout windows). Ship 2 example profiles, clearly marked as examples. | EOD trailing updates only at session close. Lock stops the trail. |
| R-05 | Medium | `session.py` | No **CME holiday / early-close** calendar. `must_flatten` (16:55 ET daily) is futures logic that would wrongly flatten 45-DTE options. | Trading into a closed market. Forced liquidation of options. | Versioned holiday file (CME). Separate session policy per engine. | Christmas → closed. Options engine ignores the futures flatten rule. |
| R-06 | Low | `RiskManager.evaluate` | No post-fill validation (actual fill price/qty vs intent). | A partial or slipped fill changes realized risk. | `on_fill()` recomputes risk-at-stop from the actual fill; alerts if > cap. | Fill 2 ticks worse → recorded risk updated. |

### D. Data, timestamps, leakage

| ID | Sev | File · function | Problem | Why it matters | Correction | New test |
|---|---|---|---|---|---|---|
| D-01 | **High** | `db/schema.sql` (`bars_1m.ts` = bar **open**) vs `decision/engine.py · Bars` ("bar that just **closed** at ts") and `synthetic.py` (open-time index) | Conflicting timestamp conventions. If bars are stamped at open and treated as close, the engine acts 1 minute early. That is **look-ahead** in a backtest, and session checks are off by 1 bar. | Silent leakage once real data is loaded. | One convention: store `ts_open`; `decision_ts = ts_open + bar_length`. A `TimeGuard` asserts `data.ts_close ≤ decision_ts`. | Feeding a bar whose close is after decision_ts raises. |
| D-02 | **High** | *missing* | No data layer: no importer, validation, gap/duplicate/stale detection, or contract-roll handling. | Phase 11. Nothing real can be tested. | `data/` package: loaders (CSV/Parquet, Databento-style), validators, gap ledger, roll calendar (volume-based or fixed), raw vs processed separation. | Duplicates/gaps/off-grid prices detected. Roll never mixes months inside a feature window. |
| D-03 | Medium | `research/build.py` | Train/test splitting is done by the caller; there is **no walk-forward / purge / embargo** implementation yet. | The demo uses one split; real research needs automation. | `research/walkforward.py`: rolling folds, purge = label horizon, embargo configurable, only OOS concatenated. | Fold boundaries: no training label overlaps a test window. |

### E. Architecture, performance, tests

| ID | Sev | Area | Problem | Correction |
|---|---|---|---|---|
| A-01 | **High** | broker / execution | Not implemented (by plan). No order state machine, idempotency or reconciliation. | Phase 12 design already in ARCHITECTURE §7. Implement `Broker` ABC + `SimBroker` + state machine with the spec's 9 states before any broker adapter. |
| A-02 | Medium | engine separation | Futures and options live in separate modules but share no common `Decision` record/persistence, and options config is not env-loaded. | `engines/futures`, `engines/options` with a shared `DecisionRecord` + `ModelVersion`. `OptionsConfig` via env. |
| A-03 | Medium | performance | Python loops: `trailing_percentile` O(n·w), `rolling_vol`, per-bar `classify_regime`, labeling. ~700k bars (2y of 1-min) would take tens of minutes or more. | Vectorize (numpy sliding windows / pandas rolling rank). Incremental pipeline for live. Benchmark test with a time budget. |
| A-04 | Medium | Monte Carlo | Ruin level is static only (no trailing DD). No daily-loss-limit breach simulation. No IV/slippage/commission shock grid. | Trailing/EOD drawdown paths, daily buckets, stress grid (Phase 10). |
| A-05 | Low | Pine | Not compiled in TradingView. Shows "DECISION LONG/SHORT", which can read as an order. | Rename to "STATISTICAL ESTIMATE"; add a data-provenance row (historical/estimated); compile and fix in TradingView. |
| T-01 | — | tests | Missing: risk persistence, label trade-through/ambiguity, calibration metrics, timestamp guard, feature parity, options via RiskManager, skew/vol-shock options, holiday calendar, walk-forward purge, performance budget. | Each listed with its finding above. |

---

## 2. What is verified correct (kept as is)

- Black-76 price/Greeks/IV (parity, finite differences, round-trip tests).
- First-passage, running-max and range probabilities (vs simulation).
- Beta-Binomial update and forgetting-factor stationary size.
- Variance-ratio robust z* (fixed earlier: √n factor).
- Iron condor payoff, breakevens, exact max-loss formula.
- Martingale correction of the terminal distribution.
- Kelly at the **lower** bound of p, κ ≤ 0.5 enforced.
- Live gate (3 independent switches), secrets redaction.
- Non-overlapping events in research (prevents sample inflation).

---

## 3. Prioritized implementation plan

Order = risk to capital first, then validity of evidence, then infrastructure. Nothing working is deleted. Changed behaviour sits behind config defaults that are **more conservative** than today.

| Step | Items | Destructive? | Output |
|---|---|---|---|
| **1. Safety core** | R-01 persistent risk state, R-02 account-state flag, R-03 day roll, O-01 options → RiskManager, R-05 holiday calendar + per-engine session policy | No (additive) | Restart-safe risk, options under risk authority |
| **2. Evidence validity** | F-01 trade-through, F-02 ambiguity flag, D-01 timestamp convention + TimeGuard, F-03 block-bootstrap/HAC bounds + n_eff, F-05 weighted outcomes, F-07 shared FeaturePipeline | Changes labels/bounds (results get **more** conservative) | Unbiased labels, honest confidence |
| **3. Calibration & regime validation** | F-04 calibration module, F-08 regime states + validation, F-09 session/event conditioning, F-10 time-to-exit, F-11 itemized costs | No | Every probability reported with n, n_eff, CI, period, regime, model version |
| **4. Data layer + futures backtester** | D-02, D-03, A-03, A-04 | No | Walk-forward OOS report on real MNQ data |
| **5. Options realism** | O-02 quotes-only credit, O-03 skew, O-04 stochastic IV, O-05 contract spec, O-06 liquidity/expiry, O-07 RV forecaster, O-08, O-09, O-10, O-11 | Changes options EV (more conservative) | Options decision only from real chains |
| **6. Options backtest** | Needs historical MNQ option quotes | No | OOS options report |
| **7. Execution** | A-01 Broker ABC, SimBroker, order state machine, reconciliation → broker adapter | No | Paper trading |
| **8. Surfaces** | A-05 Pine fixes, webhook, dashboard (Phase 15) | No | Operator UI |

### External dependencies (cannot be fabricated)

| Need | For | Status |
|---|---|---|
| Real MNQ/NQ 1-min (ideally tick + bid/ask) history, ≥ 2 years | Steps 2–4 | **Missing.** Vendor or your export required |
| Historical MNQ option chains (bid/ask, OI, volume) | Step 6 | **Missing.** Paid data (e.g. CME via a vendor) |
| Official MNQ option contract specs | O-05 | Fetch from CME and version it |
| Broker API credentials (tastytrade or Tradovate) | Step 7 | Your choice pending |
| Economic event calendar source | F-09 | Choose a source |

## Implementation progress

| Step | Status | Commit / notes |
|---|---|---|
| 1. Safety core | **Done** | a268d09 |
| 2. Evidence validity | **Done** | 7825360 |
| 3. Calibration & regime validation | **Done** | `quant/calibration.py` (Brier, log loss, BSS, reliability+Wilson, ECE, logistic slope, verdict); `research/walkforward.py` (rolling/anchored folds, embargo = horizon by default, labels purged at slice end, OOS-only calibration and EVIDENCED-setup P/L); `research/regime_validation.py` (forward RV by regime with bootstrap CI, trend continuation with Wilson CI, Kruskal-Wallis). F-09/F-10/F-11 landed in step 2. |
| 4. Data layer + futures backtester | **Done (code)** — needs real data | `data/loader.py` (CSV/Parquet, UTC open-time convention, duplicates/unsorted/invalid/off-grid counted, gap ledger vs CME calendar, stale runs, `quality_ok`; Panama back-adjust from overlapping contracts); `backtest/futures.py` (real engine + RiskManager, next-bar-open fills with spread/slippage, latency, rejects, partial fills, trade-through TP, gap stops, ambiguity, time/forced exits; metrics: DD duration, Calmar, cost share, by regime/session/month/setup; cost sensitivity); `quant/monte_carlo.py` `run_account_mc` (static/EOD trailing, daily-loss breach, target-before-breach, recovery) and `stress_grid`; `scripts/run_backtest.py`. Edge-store sample bounds cached per (setup, n, alpha). |
| 5. Options realism | **Done (code)** — needs real chains | O-02 `options/chain.py` + `decide_condor_from_chain` (credit = natural bid/ask, optional mid improvement; exit slippage = quoted half-spreads; `CondorDecision.pricing` = quotes/model, only `executable` if quotes); `decide_condor` kept as model ANALYSIS (labeled). O-03 `quant/distributions.py` Hansen skewed-t (+ MLE fit). O-04 stochastic log-IV (mean reversion, spot-vol corr −0.7, crash jumps) re-marking on a price×IV grid. O-05 versioned `ContractSpec` (`verified=False` blocks trading). O-06 `LiquidityConfig` (OI, volume, abs/rel spread, short-leg bid, quote age), listed-expiry selection. O-07 `quant/rv_forecast.py` HAR-logRV with upper band → stress, rolling OOS QLIKE/MSE vs naive. O-08 total EV objective (step 1). O-09 `mc_ci` rename + RV ±20% `model_band`. O-10 constant-maturity 30D ATM IV (total-variance interpolation). O-11 `rate` in config, BAW American pricing. All parameters of the real-world model are placeholders until fitted to MNQ data. |
| 6. Options backtest | **Done (framework)** — needs historical chains | `backtest/options.py`: `load_chain_snapshots` (CSV/Parquet schema), replay through `decide_condor_from_chain`, natural-price marks/exits (take-profit, exit DTE, forced), online constant-maturity IV-rank history (no look-ahead), unmarkable-step counter, unresolved-expiry settlement flagged, RiskManager on every step. `data/synthetic.py::synthetic_option_chains` exists for tests only. Chain IVs cached; ATM IV from near-the-money strikes. |
| 7. Execution | **Done (sim + paper)** — real broker adapter pending credentials | `execution/orders.py` 9-state machine (CREATED, SUBMITTED, ACKNOWLEDGED, PARTIALLY_FILLED, FILLED, CANCEL_PENDING, CANCELLED, REJECTED, UNKNOWN) with illegal-transition errors, fill dedupe, overfill guard, deterministic `cl_ord_id`; `execution/broker.py` Broker ABC; `execution/sim_broker.py` (same fill rules as backtester, OCO, fault injection: rejects, partial fills, lost acks, disconnect); `execution/manager.py` (idempotent submit, OrderStore SQLite journal, child stop/target resized to filled qty, ack timeout → UNKNOWN → entries blocked, protection deadline → resend once → emergency flatten + kill switch, rejected stop → emergency flatten, reconciliation books missed fills and resolves UNKNOWN, restart with open orders → uncertain); `execution/gate.py` BACKTEST→PAPER→LIVE with paper-evidence criteria; `runtime/paper.py` paper loop. Known sim difference: children go live one bar after the entry fill (the broker OSO attaches them immediately live). |
| 8. Surfaces | **Done** — Pine not compiled in TradingView here | A-05 Pine: TP trade-through input, gap-through stop exits, robust Lo-MacKinlay z* (same formula as Python), ambiguity share, samples-since date, model version, "STATISTICAL ESTIMATE" label, webhook passphrase + `kind:"candidate"` in alert JSON. `api/app.py`: `/health`, `/api/state`, operator kill/release/auto-trading (token, constant-time compare; disabled if unset), `/webhooks/tradingview` (passphrase, optional IP allowlist, schema validation, stale/future rejection, dedupe, candidate-only). `api/dashboard.html`: risk, position, latest decision with reasons, stage gates, orders, closed trades, candidates, alerts, execution journal; all untrusted text rendered via textContent. |
