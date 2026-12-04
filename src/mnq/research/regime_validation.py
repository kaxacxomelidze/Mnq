"""Does the regime label predict what happens next? (audit F-08, spec Phase 5)

For non-overlapping decision bars (every `horizon` bars, to limit dependence):
  forward realized vol   = std of the next `horizon` log returns
  forward direction      = sign of the next `horizon`-bar return
Per regime: n, mean forward RV with a bootstrap CI, and for trend regimes the share of
forward returns in the trend direction with a Wilson CI (vs 50%).
Kruskal-Wallis tests whether forward RV differs across regimes at all. A regime set that does
not separate outcomes should be merged rather than used to split samples.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import kruskal

from mnq.quant.stats import wilson_interval


def regime_validation(df: pd.DataFrame, feats: pd.DataFrame, horizon: int = 30, alpha: float = 0.05,
                      seed: int = 0) -> dict:
    c = df["close"].to_numpy(float)
    r = np.diff(np.log(c))
    rng = np.random.default_rng(seed)
    rows = []
    for t in range(0, len(c) - horizon - 1, horizon):
        if not feats["data_ok"].iat[t]:
            continue
        fwd = r[t:t + horizon]                    # returns from bar t close onwards
        rows.append((feats["regime"].iat[t], float(fwd.std(ddof=1)), float(fwd.sum())))
    if not rows:
        return {"n": 0, "regimes": {}, "kruskal_p": None}
    data = pd.DataFrame(rows, columns=["regime", "fwd_rv", "fwd_ret"])
    out = {}
    groups = []
    for reg, g in data.groupby("regime"):
        v = g["fwd_rv"].to_numpy()
        boots = rng.choice(v, size=(2000, v.size), replace=True).mean(axis=1) if v.size > 1 else v
        item = {"n": int(v.size), "fwd_rv_mean": float(v.mean()),
                "fwd_rv_ci": (float(np.quantile(boots, alpha / 2)), float(np.quantile(boots, 1 - alpha / 2)))}
        if reg in ("TRENDING_UP", "TRENDING_DOWN"):
            sgn = 1 if reg == "TRENDING_UP" else -1
            hits = int((np.sign(g["fwd_ret"]) == sgn).sum())
            item["p_continue"] = hits / len(g)
            item["p_continue_ci"] = wilson_interval(hits, len(g), alpha)
        out[reg] = item
        if v.size >= 5:
            groups.append(v)
    kw = float(kruskal(*groups).pvalue) if len(groups) >= 2 else None
    return {"n": int(len(data)), "regimes": out, "kruskal_p": kw,
            "separates_volatility": kw is not None and kw < alpha}
