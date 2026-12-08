"""Attribution analysis (Phase 3): node-level calibration regression with a cluster
bootstrap (real arm, Algorithm 2) and the factorial model (synthetic arm).

h_loc is the node's local homophily measure. PRIMARY analysis uses raw h_i (what message
passing actually aggregates), which estimates the DIRECT effect of rarity holding
neighbourhood composition fixed. h_tilde (chance-adjusted) is a sensitivity analysis only.
See Phase 3 revision note: rarity -> neighbourhood composition is a mediating path, not a
confounder, so it must not be adjusted away.

Sign convention for gamma: >0 means nodes with a higher covariate are right MORE often
than their confidence says (under-confident); <0 means over-confident.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

COVARIATES = ["logit_conf", "r", "h_loc", "r_x_h", "log_deg"]


def build_node_table(probs, y, h_loc, deg, class_prior, seed, view="pred") -> pd.DataFrame:
    """One row per test node. r = -log prior of the predicted (view='pred') or true
    (view='true') class. Isolated nodes (no h_loc) are dropped."""
    conf = probs.max(1)
    pred = probs.argmax(1)
    cls = pred if view == "pred" else y
    r = -np.log(np.asarray(class_prior)[cls])
    df = pd.DataFrame({
        "seed": seed,
        "correct": (pred == y).astype(int),
        "conf": conf,
        "r": r,
        "h_loc": h_loc,
        "log_deg": np.log1p(deg),
    })
    return df[np.isfinite(df["h_loc"])].reset_index(drop=True)


def _design(df: pd.DataFrame, stats: dict | None = None):
    """Standardise r, h_loc, log_deg (using `stats` if given) and build X."""
    if stats is None:
        stats = {c: (df[c].mean(), df[c].std(ddof=0) or 1.0) for c in ["r", "h_loc", "log_deg"]}
    z = {c: (df[c].to_numpy() - m) / s for c, (m, s) in stats.items()}
    conf = np.clip(df["conf"].to_numpy(), 1e-6, 1 - 1e-6)
    X = np.column_stack([np.log(conf / (1 - conf)), z["r"], z["h_loc"], z["r"] * z["h_loc"], z["log_deg"]])
    return X, stats


def fit_calibration_regression(df: pd.DataFrame, stats: dict | None = None) -> dict | None:
    """Unpenalised logistic regression of correctness. Returns alpha, beta, gamma_*.
    Returns None if the outcome has a single class (fit impossible)."""
    y = df["correct"].to_numpy().astype(float)
    if y.min() == y.max():
        return None
    X, _ = _design(df, stats)
    w = _logistic_mle(X, y)
    if w is None:
        return None
    return {"alpha": float(w[0]), "beta": float(w[1]), "gamma_r": float(w[2]),
            "gamma_h": float(w[3]), "gamma_rh": float(w[4]), "gamma_d": float(w[5])}


def _logistic_mle(X: np.ndarray, y: np.ndarray):
    """Unpenalised logistic regression by L-BFGS (version-independent; sklearn's API for
    'no penalty' changed in 1.8). Returns [intercept, coefs...] or None if not converged
    (e.g. perfect separation)."""
    Xb = np.column_stack([np.ones(len(X)), X])

    def f(w):
        eta = Xb @ w
        # log(1 + exp(eta)) computed stably
        ll = np.sum(np.logaddexp(0, eta) - y * eta)
        p = 0.5 * (1 + np.tanh(0.5 * eta))
        return ll / len(y), Xb.T @ (p - y) / len(y)

    res = minimize(f, np.zeros(Xb.shape[1]), jac=True, method="L-BFGS-B",
                   options={"maxiter": 2000, "gtol": 1e-8})
    if not res.success or np.any(np.abs(res.x) > 50):
        return None
    return res.x


def cluster_bootstrap(df: pd.DataFrame, B: int = 1000, seed: int = 0) -> pd.DataFrame:
    """Algorithm 2: resample seeds with replacement, then nodes within each seed.
    Standardisation statistics are fixed from the full table so coefficients are comparable."""
    rng = np.random.default_rng(seed)
    _, stats = _design(df)
    point = fit_calibration_regression(df, stats)
    groups = {s: g.index.to_numpy() for s, g in df.groupby("seed")}
    seeds = np.array(list(groups))
    rows, dropped = [], 0
    for _ in range(B):
        idx = []
        for s in rng.choice(seeds, len(seeds), replace=True):
            members = groups[s]
            idx.append(rng.choice(members, len(members), replace=True))
        sample = df.loc[np.concatenate(idx)]
        try:
            res = fit_calibration_regression(sample, stats)
        except Exception:
            res = None
        if res is None:
            dropped += 1
            continue
        rows.append(res)
    boot = pd.DataFrame(rows)
    summary = []
    for k in (point or {}):
        lo, hi = np.percentile(boot[k], [2.5, 97.5]) if len(boot) else (np.nan, np.nan)
        summary.append({"coef": k, "estimate": point[k], "ci_low": lo, "ci_high": hi,
                        "excludes_zero": bool(lo > 0 or hi < 0)})
    out = pd.DataFrame(summary)
    out.attrs["dropped_resamples"] = dropped
    out.attrs["dropped_share"] = dropped / B
    return out


def factorial_effects(run_df: pd.DataFrame, outcome: str, B: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Synthetic arm: Y = mu + a log(rho) + b h + c log(rho) h + e, fitted by least squares on
    run-level rows (columns rho, h, seed, outcome). CIs by resampling seeds within each cell."""
    rng = np.random.default_rng(seed)

    def fit(d):
        lr = np.log(d["rho"].to_numpy())
        h = d["h"].to_numpy()
        X = np.column_stack([np.ones(len(d)), lr, h, lr * h])
        beta, *_ = np.linalg.lstsq(X, d[outcome].to_numpy(), rcond=None)
        return beta

    d0 = run_df.dropna(subset=[outcome])
    point = fit(d0)
    cells = [g for _, g in d0.groupby(["rho", "h"])]
    boots = []
    for _ in range(B):
        samp = pd.concat([g.sample(len(g), replace=True, random_state=int(rng.integers(1 << 31))) for g in cells])
        boots.append(fit(samp))
    boots = np.array(boots)
    names = ["mu", "a_log_rho", "b_h", "c_interaction"]
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return pd.DataFrame({"term": names, "estimate": point, "ci_low": lo, "ci_high": hi,
                         "excludes_zero": (lo > 0) | (hi < 0)})
