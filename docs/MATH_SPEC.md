# Mathematical Model Specification

Notation: prices in index points. MNQ point value V = $2, tick = 0.25 pt = $0.50.
All estimates use information available at decision time *t* only.

---

## 1. Cost model

Per contract, per round trip, in dollars:

```
C = 2·c_side + V·(s_entry + s_stop·q_sl)
```
- `c_side`: commission + exchange + clearing + NFA per side.
- `s_entry`: expected entry slippage in points (market order, includes half-spread).
- `s_stop`: extra slippage on the stop fill. It applies only when the stop is hit (probability `q_sl`). TP limits are assumed to fill at the limit price, with no positive slippage.

## 2. Expected value

For a bracket with TP distance `a` pts and SL distance `b` pts:

```
W = V·a                      (gross $ win per contract)
L = V·b + V·s_stop           (gross $ loss per contract incl. stop slippage)
EV = p·W − (1−p)·L − 2·c_side − V·s_entry
```

Time-outs (neither barrier hit within horizon H) are a third outcome. They are closed at market with realized PnL `R_to`. In general:

```
EV = p_tp·W − p_sl·L + p_to·E[R_to] − fixed_costs
```

**Confidence:** EV is a linear function of p. With `p_lo` = lower bound of the one-sided (1−α_eff) credible interval of p, the conservative estimate is `EV_lo = EV(p_lo)`.
When outcome samples exist, EV_lo is also computed from the empirical $ outcomes: one-sided Student-t bound `mean − t_{1−α,n−1}·s/√n`. A bootstrap percentile bound is used if n < 30 or skew is extreme. The decision uses **min** of the available bounds.

**Rule:** trade only if `EV_lo > 0` **and** `n_eff ≥ n_min` (default 100). α is fixed in advance (default 0.05) and Bonferroni-adjusted by the number of setups evaluated: `α_eff = α/K`. It is not a tuned parameter.

## 3. Probability engine

Baseline model: arithmetic Brownian motion `dX = μ dt + σ dW` (good at intraday horizons, where price ≈ level and returns are small).

**3.1 TP before SL** (long; for a short, flip the sign of μ):

```
k = 2μ/σ²
P(hit +a before −b) = (1 − e^{k·b}) / (e^{−k·a} − e^{k·b})        μ ≠ 0
                    = b/(a+b)                                      μ = 0
```
Key implication: with μ ≈ 0 (the realistic estimate at short horizons), `P = b/(a+b)`. Then gross EV = `V·(p·a − (1−p)·b) = 0` exactly, and net EV = −costs. **The geometry of the bracket alone never produces an edge.** Edge has to come from an empirically measured conditional probability that differs from `b/(a+b)`.

**3.2 Directional probability over horizon T:**
`P(X_T > 0) = Φ(μT / (σ√T))`.

**3.3 Probability of adverse excursion ≥ d before T** (running minimum of ABM):
```
P(min_{s≤T} X_s ≤ −d) = Φ((−d − μT)/(σ√T)) + e^{−2μd/σ²} · Φ((−d + μT)/(σ√T))
```
(Driftless: `2Φ(−d/(σ√T))`.)

**3.4 Probability of staying within ±c over T** (driftless, two-sided barrier):
```
P = (4/π) Σ_{k≥0} (−1)^k/(2k+1) · exp(−(2k+1)²π²σ²T / (8c²))
```
Truncated when terms < 1e-12.

**3.5 Empirical estimator (primary).** P(TP before SL | setup) is estimated from triple-barrier labels (§6) with a Beta posterior (§4). The ABM formulas supply the **prior** and serve as sanity checks.

**Drift μ:** not estimated from a short window. That is noise. Default μ = 0. An optional μ estimate needs a t-stat > 2 over the training window and is shrunk toward 0: `μ_shrunk = μ̂ · max(0, 1 − 1/t²)` (James–Stein-style).

## 4. Bayesian engine

Beta–Binomial with exponential forgetting:

```
prior:     α₀ = p₀·n₀,  β₀ = (1−p₀)·n₀          p₀ = b/(a+b), n₀ = 20 by default
update:    α ← λ·α + (1−λ)·α₀ + w
           β ← λ·β + (1−λ)·β₀ + (1−w)            w ∈ {0,1}
```
- λ ∈ (0, 1] is the forgetting factor. The effective sample size is bounded by ≈ 1/(1−λ) + n₀ (λ = 0.999 → ~1000 obs). Decaying toward the prior (not toward 0) keeps the posterior proper.
- One observation moves the mean by at most ~1/(α+β). That is the "no overreaction" guarantee.
- Outputs: mean `α/(α+β)`, equal-tailed credible interval from the Beta quantiles, `n_eff = α+β−n₀`.

## 5. Volatility engine

| Estimator | Definition |
|---|---|
| True range | `TR_t = max(H_t−L_t, |H_t−C_{t−1}|, |L_t−C_{t−1}|)` |
| ATR (Wilder) | `ATR_t = ATR_{t−1} + (TR_t − ATR_{t−1})/n`, seeded with SMA(TR, n) |
| Log returns | `r_t = ln(C_t/C_{t−1})` |
| Realized vol | `σ_RV = √(Σ r²)` over window; annualized `× √(periods_per_year/window)` |
| Rolling vol | sample std of r over window × √(periods per year) |
| EWMA | `σ²_t = λσ²_{t−1} + (1−λ) r²_{t−1}`, λ = 0.94 (RiskMetrics), no look-ahead |
| GARCH(1,1) | `σ²_t = ω + α r²_{t−1} + β σ²_{t−1}`, Gaussian MLE, constraints ω>0, α,β≥0, α+β<1 |

Vol-regime bucket: percentile rank of current EWMA vol within its **own trailing** window (default 20 sessions). `LOW` < 20th, `HIGH` > 80th, `EXTREME` > 97th, otherwise `NORMAL`.

## 6. Triple-barrier labeling

For each bar *t* (entry at the open of *t+1*), with ATR measured at *t*:
`TP = entry ± a·ATR_t`, `SL = entry ∓ b·ATR_t`, horizon H bars, both rounded to tick.
Scan bars t+1..t+H. The first barrier touched sets the label (+1 TP / −1 SL). A bar touching both counts as SL. If neither is touched, the label is 0 (time-out) and the exit is the close of bar t+H.
Features use data ≤ t. Labels use data > t. During training, samples within H bars of the test window start are **purged**.

## 7. Market regime

Computed on a trailing window of N log returns:

- **Variance ratio** (Lo–MacKinlay, heteroskedasticity-robust z*): `VR(q) = Var(r_t + … + r_{t−q+1}) / (q·Var(r_t))`. VR > 1 with z* > 1.96 means trending/persistent. VR < 1 with z* < −1.96 means mean-reverting.
- **Efficiency ratio** (Kaufman): `|C_t − C_{t−N}| / Σ|ΔC|`, in [0, 1].
- **Trend t-stat:** t-stat of the mean log return with Newey–West SE (lag = ⌊4(N/100)^{2/9}⌋). Under a random walk this is ~N(0,1). (Regressing *price levels* on time is avoided: on a random walk it gives spurious significance.)

Classification:
```
UNSTABLE  if vol bucket = EXTREME or vol-of-vol z > 3 or data stale
TRENDING  if |trend t| > 2.5 and VR z* > 1.96  (direction = sign of slope)
RANGING   if VR z* < −1.96 or (|trend t| < 1 and ER < 0.2)
NEUTRAL   otherwise
```
Thresholds are conventional significance levels and are reported with the metrics, so research can check if regime labels actually separate outcomes (that check is done in Phase 2, not assumed).

## 8. Kelly sizing

Binary bracket with net win `W'` and net loss `L'` ($ per contract, costs included), `b = W'/L'`:
```
f* = p − (1−p)/b      (fraction of equity to risk)
```
- Use `p_lo` (lower bound), not the mean. If `f* ≤ 0`, size is 0.
- Applied fraction: `f = κ·f*` with κ = 0.25 by default (quarter Kelly). Hard ceiling κ ≤ 0.5. Full Kelly is not allowed.
- Contracts: `floor(f·Equity / L')`, then clipped by the risk-manager caps (§9 of the architecture doc).

General (non-binary) outcomes: `f* = argmax_f E[ln(1 + f·R/L')]`, solved numerically over the empirical outcome distribution.

## 9. Monte Carlo

Input: per-trade net PnL samples (from OOS backtest or live).
- **IID bootstrap** and **stationary block bootstrap** (Politis–Romano, mean block length ℓ) to keep serial dependence.
- N paths (default 10,000) × T trades (default 500).
- Outputs: distribution of final PnL (5/50/95 pct), max drawdown distribution, P(max DD ≥ X), longest losing streak distribution, **risk of ruin** = P(equity touches ruin level before T), P(daily-loss limit breach) if trades-per-day is given.
- Robustness: rerun with the win rate degraded by δ (default 2 percentage points) and costs raised 25%. A strategy that is ruined by that perturbation is rejected.

## 10. Performance statistics

Win rate with Wilson CI. Profit factor = Σwins/|Σlosses|. Expectancy = mean net PnL. Sharpe/Sortino on **daily** PnL, annualized with √252. Sortino uses downside deviation w.r.t. 0. Max DD on the cumulative equity curve. Recovery factor = net profit / max DD.

---

## 11. Options engine (Sosnoff-style short premium on MNQ options)

**Pricing:** Black-76 for options on futures. `d1 = (ln(F/K) + σ²T/2)/(σ√T)`, `C = e^{−rT}(F N(d1) − K N(d2))`, `P = e^{−rT}(K N(−d2) − F N(−d1))`. Greeks are analytic (verified against finite differences in tests). IV comes from Brent root-finding inside the no-arbitrage bounds.

**Structure:** a short iron condor. Short strikes sit at |Δ| = 0.16 (≈ 1 sd), rounded **away** from the money to the listed grid. Long wings are `w` strikes further out.
- Max loss (exact, known before entry): `(w − credit)·$2 + entry commissions + exit commissions/slippage`. Hard cap `max_loss_usd` (default **$100**).
- Credit = mid − 4·slippage per leg, floored to the premium tick.

**Where the edge comes from:** for any payoff, `E_real[payoff]` under a lognormal at σ_real equals its Black-76 value at σ_real. So
`EV_expiry = credit(IV) − Value(σ_real) − costs`. That is > 0 roughly when IV > future realized vol: the **volatility risk premium**. No VRP means no edge, and the tests prove EV = 0 when IV = RV with no costs.

**Conservative real-world model used for decisions:**
- Log returns Student-t with ν = 4 (fat tails), unit variance, scaled to σ_real·1.15 (stress for forecast error).
- Martingale-corrected so E[F_T] = F (no drift assumed).

**Management (Sosnoff rules), Monte Carlo:**
- Daily t-distributed steps. The condor is re-marked with Black-76 at the entry IVs (sticky strike).
- Close at 50% of credit, else at 21 DTE. Every close pays commissions + slippage.
- Outputs win rate (Wilson CI), average win/loss, EV, **EV lower bound**, and worst case.

**Trade rule:** IV rank ≥ 30 AND max loss ≤ cap AND managed EV lower bound > 0 AND stressed expiry EV > 0. The wing width maximizes the managed EV lower bound subject to the cap. IV rank 30 is a tastytrade convention and must be validated in backtest; it is not assumed.

**Known model limits (stated, not hidden):**
- Sticky-strike re-marking ignores IV changes during the trade (a vol spike makes losses worse than modeled; the vol stress partly covers this).
- No early-assignment modeling.
- Strike grid, premium tick and fees are configurable and **must be checked against the live MNQ option chain and the broker's fee schedule**.

## 12. Options realism (audit step 5)

- **Skewed-t (Hansen 1994)**, standardized: c = Γ((η+1)/2)/(√(π(η−2))Γ(η/2)), a = 4λc(η−2)/(η−1), b² = 1+3λ²−a²;
  f(z) = b·c·(1 + ((bz+a)/(1∓λ))²/(η−2))^(−(η+1)/2) for z < −a/b (−) / ≥ (+). λ < 0 ⇒ heavier down tail.
- **Stochastic IV**: x_{t+1} = (1−κ)x_t + σ_IV(ρ z_t + √(1−ρ²) ε_t) + J_t·j_IV; marks use iv(K)·e^{x_t}.
  Price: ln step = σ_d z_t + J_t·j_r, then normalized so E[F_{t+1}|F_t] = F_t.
- **HAR-logRV**: ln RV̄_{t+1..t+h} = β₀ + β_d ln RV_t + β_w ln RV_w + β_m ln RV_m + e; forecast var = e^{μ+s²/2};
  upper band e^{μ+z_{1−α}s}; stress factor = σ_hi/σ. QLIKE = mean(RV/f − ln(RV/f) − 1).
- **Constant-maturity IV**: w(T) = σ²T linear in T between bracketing expiries; σ_cm = √(w(T*)/T*).
- **Executable credit**: natural = bid(PS)+bid(CS)−ask(PL)−ask(CL); credit = natural + m·(mid−natural), floored to tick.
- **BAW (b = 0)**: American = European + A·(F/F*)^q with q₂ = (1+√(1+4M/K))/2, q₁ = (1−√(1+4M/K))/2, M = 2r/σ², K = 1−e^{−rT}.
