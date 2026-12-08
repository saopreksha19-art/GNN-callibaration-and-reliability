"""Phase 5: pre-registered hypothesis tests (H1-H8) with Holm correction, the regression
sensitivity analyses, and every table and figure of the report's Results chapter.

Usage (from the project folder; about 1 hour, mostly the joint cluster bootstrap):
    python scripts/phase5.py all --B 200 2>&1 | tee results/phase5_log.txt

Stages can be run alone:  tests | regression | figures.  Bootstraps are cached in
results/phase5/cache/, so re-running 'all' after a crash only redoes what is missing.
Outputs: results/phase5/tables/*.csv + *.tex and results/phase5/figures/*.pdf + *.png.

Statistics (fixed before running, Phase 2/3 plan):
  * p-values are bootstrap-Wald: z = estimate / bootstrap SD, two-sided normal p. (Percentile
    p-values cannot go below 2/B, too coarse for Holm across ~50 tests.)
  * Holm correction across ALL headline tests of H1-H8 together (one family).
  * Run-level contrasts: paired by seed/split, bootstrap over runs (B_run = 4000).
  * Node-level regression: cluster bootstrap (seeds, then nodes within seed), GCN and MLP
    resampled JOINTLY on the same nodes so their difference (H5) is paired.
Deviation from the plan, stated in the report: the synthetic arm of H1-H3 uses the factorial
model's coefficients (one test each) instead of 'CI excludes 0 in >= 2/3 of cells'.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from calib_gnn import attribution  # noqa: E402

RES = ROOT / "results"
OUT = RES / "phase5"
REAL_A = ["amazon_ratings", "computers", "cora", "roman_empire", "tolokers"]
NAMES = {"amazon_ratings": "Amazon-ratings", "computers": "Amazon-Computers", "cora": "Cora",
         "roman_empire": "Roman-empire", "tolokers": "Tolokers", "citeseer": "CiteSeer", "pubmed": "PubMed",
         "chameleon_filtered": "Chameleon-f", "squirrel_filtered": "Squirrel-f", "csbm": "cSBM"}
B_RUN = 4000
SHORT = {"amazon_ratings": "Am.-ratings", "computers": "Am.-Comp.", "cora": "Cora", "roman_empire": "Roman-emp.",
         "tolokers": "Tolokers", "Amazon-ratings": "Am.-ratings", "Amazon-Computers": "Am.-Comp.",
         "Roman-empire": "Roman-emp.", "Chameleon-f": "Cham.-f", "Squirrel-f": "Squir.-f"}


# ============================================================================ helpers
def load(exp: str) -> pd.DataFrame:
    import analyze  # reuse the enrichment (relative cwECE for early runs)
    analyze.RES = RES
    return analyze.load(exp)


def wald(est: float, sd: float) -> float:
    if not np.isfinite(est) or not np.isfinite(sd) or sd <= 0:
        return np.nan
    return float(2 * norm.sf(abs(est) / sd))


def boot_mean(x, B: int = B_RUN, seed: int = 0) -> dict:
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return {"estimate": np.nan, "ci_low": np.nan, "ci_high": np.nan, "sd": np.nan, "p": np.nan, "n": len(x)}
    rng = np.random.default_rng(seed)
    bs = rng.choice(x, (B, len(x))).mean(1)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    sd = bs.std(ddof=1)
    return {"estimate": x.mean(), "ci_low": lo, "ci_high": hi, "sd": sd, "p": wald(x.mean(), sd), "n": len(x)}


def holm(p: pd.Series) -> pd.Series:
    p = p.astype(float)
    ok = p.notna()
    order = p[ok].sort_values()
    m = len(order)
    adj = np.minimum(1.0, np.maximum.accumulate((m - np.arange(m)) * order.to_numpy()))
    out = pd.Series(np.nan, index=p.index)
    out[order.index] = adj
    return out


def to_latex(df: pd.DataFrame, path: Path, caption: str, label: str, fmt: dict | None = None,
             size: str = "\\footnotesize") -> None:
    fmt = fmt or {}
    cols = list(df.columns)
    lines = ["\\begin{table}[htbp]", "\\centering", f"\\caption{{{caption}}}", f"\\label{{{label}}}", size,
             "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{|" + "|".join("l" if df[c].dtype == object else "r"
                                                                         for c in cols) + "|}", "\\hline",
             " & ".join(f"\\textbf{{{c}}}" for c in cols) + " \\\\", "\\hline"]
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r[c]
            if isinstance(v, (float, np.floating)):
                cells.append("--" if not np.isfinite(v) else (fmt.get(c, "{:.3f}").format(v)).replace("-", "$-$"))
            else:
                cells.append(str(v).replace("_", "\\_").replace("%", "\\%"))
        lines.append(" & ".join(cells) + " \\\\")
    lines += ["\\hline", "\\end{tabular}", "\\end{table}"]
    path.write_text("\n".join(lines) + "\n")


def save(df: pd.DataFrame, name: str, caption: str, label: str, fmt: dict | None = None, latex_cols=None):
    (OUT / "tables").mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "tables" / f"{name}.csv", index=False)
    to_latex(df[latex_cols] if latex_cols else df, OUT / "tables" / f"{name}.tex", caption, label, fmt)


def pfmt(p):
    return "--" if not np.isfinite(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


# ============================================================================ synthetic arm
def factorial_boot(d: pd.DataFrame, outcome: str, B: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Y = mu + a log(rho) + b h + c log(rho) h; seeds resampled within cells."""
    rng = np.random.default_rng(seed)
    d = d.dropna(subset=[outcome])

    def fit(x):
        lr = np.log(x["rho"].to_numpy()); h = x["h"].to_numpy()
        X = np.column_stack([np.ones(len(x)), lr, h, lr * h])
        return np.linalg.lstsq(X, x[outcome].to_numpy(), rcond=None)[0]

    point = fit(d)
    cells = [g.reset_index(drop=True) for _, g in d.groupby(["rho", "h"])]
    boots = np.array([fit(pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in cells])) for _ in range(B)])
    sd = boots.std(0, ddof=1)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return pd.DataFrame({"term": ["mu", "a_rarity", "b_homophily", "c_interaction"], "estimate": point,
                         "ci_low": lo, "ci_high": hi, "sd": sd, "p": [wald(e, s) for e, s in zip(point, sd)]})


def factorial_diff(d: pd.DataFrame, outcome: str, m1: str, m2: str, B: int = 2000, seed: int = 0) -> dict:
    """Difference in the rarity slope a between two models, resampling (cell, seed) runs jointly."""
    rng = np.random.default_rng(seed)
    p = d[d["model"].isin([m1, m2])].pivot_table(index=["rho", "h", "seed"], columns="model", values=outcome).dropna()
    p = p.reset_index()

    def slope(x, m):
        lr = np.log(x["rho"].to_numpy()); h = x["h"].to_numpy()
        X = np.column_stack([np.ones(len(x)), lr, h, lr * h])
        return np.linalg.lstsq(X, x[m].to_numpy(), rcond=None)[0][1]

    point = slope(p, m1) - slope(p, m2)
    cells = [g.reset_index(drop=True) for _, g in p.groupby(["rho", "h"])]
    bs = []
    for _ in range(B):
        s = pd.concat([g.iloc[rng.integers(0, len(g), len(g))] for g in cells])
        bs.append(slope(s, m1) - slope(s, m2))
    bs = np.array(bs)
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return {"estimate": point, "ci_low": lo, "ci_high": hi, "sd": bs.std(ddof=1), "p": wald(point, bs.std(ddof=1))}


# ============================================================================ real arm: joint regression
def _merged_tables(exp: str, dataset: str, loss: str, calibrator: str, models: list[str], cal_set: str = "cal"):
    """One frame per seed with correctness/confidence for each model on the SAME test nodes."""
    meta = load(exp).drop_duplicates("run_id").set_index("run_id")
    sel = meta[(meta["dataset"] == dataset) & (meta["loss"] == loss) & (meta["model"].isin(models))]
    per_seed = {}
    for rid, info in sel.iterrows():
        f = RES / exp / "runs" / f"{rid}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        key = f"probs__{cal_set}__{calibrator}"
        if key not in z.files:
            continue
        p, y = z[key], z["y"]
        prior = np.asarray(z["prior_r"], float)
        base = pd.DataFrame({"r": -np.log(prior[y]), "h": z["h"], "h_tilde": z["h_tilde"],
                             "log_deg": np.log1p(z["deg"])})
        seed = int(info["seed"])
        d = per_seed.setdefault(seed, base)
        d[f"correct_{info['model']}"] = (p.argmax(1) == y).astype(int)
        d[f"conf_{info['model']}"] = p.max(1)
    out = {}
    for s, d in per_seed.items():
        if all(f"conf_{m}" in d for m in models):
            out[s] = d[np.isfinite(d["h"]) & np.isfinite(d["h_tilde"])].reset_index(drop=True)
    return out


def _view(d: pd.DataFrame, model: str, hvar: str) -> pd.DataFrame:
    return pd.DataFrame({"seed": 0, "correct": d[f"correct_{model}"], "conf": d[f"conf_{model}"],
                         "r": d["r"], "h_loc": d[hvar], "log_deg": d["log_deg"]})


def joint_regression(exp: str, dataset: str, loss: str, calibrator: str, B: int, seed: int = 0) -> pd.DataFrame:
    """Variants fitted on the same resampled nodes: GCN(h), MLP(h), GCN(h_tilde), GCN(conf only)."""
    tabs = _merged_tables(exp, dataset, loss, calibrator, ["gcn", "mlp"])
    if not tabs:
        return pd.DataFrame()
    full = pd.concat(tabs.values(), ignore_index=True)
    variants = {"gcn_h": ("gcn", "h"), "mlp_h": ("mlp", "h"), "gcn_htilde": ("gcn", "h_tilde")}
    stats = {v: attribution._design(_view(full, m, hv))[1] for v, (m, hv) in variants.items()}

    def fit_all(d):
        out = {}
        for v, (m, hv) in variants.items():
            r = attribution.fit_calibration_regression(_view(d, m, hv), stats[v])
            if r is None:
                return None
            out.update({f"{v}:{k}": val for k, val in r.items()})
        c = np.clip(d["conf_gcn"].to_numpy(), 1e-6, 1 - 1e-6)
        w = attribution._logistic_mle(np.log(c / (1 - c))[:, None], d["correct_gcn"].to_numpy().astype(float))
        if w is None:
            return None
        out["gcn_confonly:alpha"], out["gcn_confonly:beta"] = float(w[0]), float(w[1])
        out["diff:gamma_r_gcn_minus_mlp"] = out["gcn_h:gamma_r"] - out["mlp_h:gamma_r"]
        out["diff:gamma_h_gcn_minus_mlp"] = out["gcn_h:gamma_h"] - out["mlp_h:gamma_h"]
        return out

    point = fit_all(full)
    rng = np.random.default_rng(seed)
    seeds = np.array(sorted(tabs))
    boots, dropped = [], 0
    for _ in range(B):
        parts = []
        for s in rng.choice(seeds, len(seeds), replace=True):
            t = tabs[s]
            parts.append(t.iloc[rng.integers(0, len(t), len(t))])
        r = fit_all(pd.concat(parts, ignore_index=True))
        if r is None:
            dropped += 1
            continue
        boots.append(r)
    bt = pd.DataFrame(boots)
    rows = []
    for k, est in point.items():
        v, coef = k.split(":")
        sd = bt[k].std(ddof=1)
        lo, hi = np.percentile(bt[k], [2.5, 97.5])
        rows.append({"dataset": dataset, "loss": loss, "variant": v, "coef": coef, "estimate": est,
                     "ci_low": lo, "ci_high": hi, "sd": sd, "p": wald(est, sd), "n_nodes": len(full),
                     "dropped_share": dropped / B})
    return pd.DataFrame(rows)


def stage_regression(a):
    cache = OUT / "cache"; cache.mkdir(parents=True, exist_ok=True)
    allres = []
    for ds in REAL_A:
        f = cache / f"joint_regression_{ds}_ce_ts_B{a.B}.csv"
        if f.exists():
            allres.append(pd.read_csv(f)); continue
        print(f"  joint cluster bootstrap: {ds} (B={a.B}) ...", flush=True)
        r = joint_regression("E3real", ds, "ce", "ts", a.B)
        if r.empty:
            print(f"  skip {ds}: no GCN+MLP CE runs found"); continue
        r.to_csv(f, index=False)
        allres.append(r)
    res = pd.concat(allres, ignore_index=True)
    res.to_csv(OUT / "regression_joint.csv", index=False)
    return res


# ============================================================================ tests H1-H8
def stage_tests(a):
    rows = []

    def add(h, family, unit, est, ci_lo, ci_hi, p, expected_sign=0, note=""):
        rows.append({"hypothesis": h, "test": family, "unit": unit, "estimate": est, "ci_low": ci_lo,
                     "ci_high": ci_hi, "p": p, "expected_sign": expected_sign, "note": note})

    # ---- synthetic arm (E1a, after TS; GCN primary) ------------------------------------
    e1 = load("E1a")
    ts = e1[e1["calibrator"] == "ts"]
    fac = factorial_boot(ts[ts["model"] == "gcn"], "cw_ece_min_rel")
    fac.to_csv(OUT / "factorial_gcn_ts.csv", index=False)
    f = fac.set_index("term")
    for h, term, sign in (("H1", "a_rarity", +1), ("H2", "b_homophily", 0), ("H3", "c_interaction", 0)):
        r = f.loc[term]
        add(h, "synthetic factorial (GCN, TS, minority rel. cwECE)", "cSBM", r["estimate"], r["ci_low"], r["ci_high"],
            r["p"], sign)
    # all models, secondary (not in Holm)
    sec = []
    for m in sorted(ts["model"].unique()):
        fm = factorial_boot(ts[ts["model"] == m], "cw_ece_min_rel"); fm.insert(0, "model", m); sec.append(fm)
    pd.concat(sec).to_csv(OUT / "factorial_all_models_ts.csv", index=False)

    # H4: sign flip, uncalibrated, true-class view, rho = 30 corners
    none = e1[(e1["calibrator"] == "none") & (e1["rho"] == e1["rho"].max())]
    for m in ("gcn", "sage"):
        g = none[none["model"] == m]
        if g.empty:
            continue
        lo_h, hi_h = g["h"].min(), g["h"].max()
        b1 = boot_mean(g[g["h"] == lo_h]["gap_true_min"])
        add("H4", f"minority over-confident, h={lo_h:g} ({m.upper()})", "cSBM", b1["estimate"], b1["ci_low"],
            b1["ci_high"], b1["p"], +1)
        b2 = boot_mean(g[g["h"] == hi_h]["gap_true_maj"])
        add("H4", f"majority under-confident, h={hi_h:g} ({m.upper()})", "cSBM", b2["estimate"], b2["ci_low"],
            b2["ci_high"], b2["p"], -1)

    # H5 synthetic: rarity slope GCN minus MLP
    d5 = factorial_diff(ts, "cw_ece_min_rel", "gcn", "mlp")
    add("H5", "synthetic rarity slope, GCN minus MLP", "cSBM", d5["estimate"], d5["ci_low"], d5["ci_high"], d5["p"], 0)

    # ---- real arm regression (E3real, CE, TS) ------------------------------------------
    reg = stage_regression(a)
    rg = reg.set_index(["dataset", "variant", "coef"])
    for ds in REAL_A:
        if (ds, "gcn_h", "gamma_r") not in rg.index:
            continue
        for h, var, coef, sign in (("H1", "gcn_h", "gamma_r", 0), ("H2", "gcn_h", "gamma_h", +1),
                                   ("H5", "diff", "gamma_r_gcn_minus_mlp", 0)):
            r = rg.loc[(ds, var, coef)]
            add(h, f"regression {coef} ({'GCN' if var == 'gcn_h' else 'GCN-MLP'}, CE, TS)", NAMES[ds],
                r["estimate"], r["ci_low"], r["ci_high"], r["p"], sign)

    # ---- H6: BS minus CE, uncalibrated minority rel cwECE ------------------------------
    def bs_ce(df, regime, sign):
        d = df[df["calibrator"] == "none"]
        if "cal_set" in d and d["cal_set"].nunique() > 1:
            d = d[d["cal_set"] == "cal_match"]
        p = d[d["loss"].isin(["ce", "bs"])].pivot_table(index=["dataset", "model", "rho", "seed"], columns="loss",
                                                         values="cw_ece_min_rel").dropna().reset_index()
        for ds, g in p.groupby("dataset"):
            b = boot_mean(g["bs"] - g["ce"])
            add("H6", f"BS minus CE, regime {regime}", NAMES.get(ds, ds), b["estimate"], b["ci_low"], b["ci_high"],
                b["p"], sign)
    e3 = load("E3real")
    e4 = load("E4")
    bs_ce(e3, "A", +1)
    bs_ce(e4, "B", -1)

    # ---- H7: after wCE/BS, raw cwECE(TS) minus cwECE(PCTS) >= 1 pp (GCN) -----------------
    g7 = e3[(e3["model"] == "gcn") & e3["loss"].isin(["wce", "bs"]) & e3["calibrator"].isin(["ts", "pcts"])]
    p7 = g7.pivot_table(index=["dataset", "loss", "seed"], columns="calibrator", values="cw_ece").dropna().reset_index()
    for (ds, loss), g in p7.groupby(["dataset", "loss"]):
        b = boot_mean(g["ts"] - g["pcts"])
        add("H7", f"cwECE TS minus PCTS after {loss.upper()} (GCN)", NAMES[ds], b["estimate"], b["ci_low"],
            b["ci_high"], b["p"], +1, note="practical threshold 0.01")

    # ---- H8: mismatched minus matched calibration set, test NLL, CE + TS ----------------
    p8 = e4[(e4["loss"] == "ce") & (e4["calibrator"] == "ts")].pivot_table(
        index=["dataset", "model", "rho", "seed"], columns="cal_set", values="nll").dropna().reset_index()
    for (ds, rho), g in p8.groupby(["dataset", "rho"]):
        b = boot_mean(g["cal_mismatch"] - g["cal_match"])
        add("H8", f"test NLL, mismatched minus matched (CE, TS), rho={rho:g}", NAMES[ds], b["estimate"],
            b["ci_low"], b["ci_high"], b["p"], +1)

    t = pd.DataFrame(rows)
    t["p_holm"] = holm(t["p"])
    t["significant"] = t["p_holm"] < 0.05
    t["direction_ok"] = np.where(t["expected_sign"] == 0, True, np.sign(t["estimate"]) == t["expected_sign"])
    t["supports"] = t["significant"] & t["direction_ok"]
    t.loc[t["hypothesis"] == "H7", "supports"] &= t.loc[t["hypothesis"] == "H7", "estimate"] >= 0.01
    t.to_csv(OUT / "tests_all.csv", index=False)
    verdicts = decide(t)
    print("\n=== Holm-corrected headline tests (one family, m = %d) ===" % t["p"].notna().sum())
    show = t[["hypothesis", "test", "unit", "estimate", "ci_low", "ci_high", "p", "p_holm", "supports"]].copy()
    with pd.option_context("display.width", 220, "display.max_rows", 200, "display.max_colwidth", 60):
        print(show.round(4).to_string(index=False))
        print("\n=== Verdicts by the pre-registered decision rules ===")
        print(verdicts.to_string(index=False))
    tab = t.copy()
    tab["p"] = tab["p"].map(pfmt); tab["p_holm"] = tab["p_holm"].map(pfmt)
    tab["CI"] = [f"[{l:.3f}, {u:.3f}]" for l, u in zip(t["ci_low"], t["ci_high"])]
    tab["Supports"] = np.where(t["supports"], "yes", "no")
    tab = tab.rename(columns={"hypothesis": "H", "test": "Test", "unit": "Data", "estimate": "Estimate",
                              "p_holm": "Holm p"})
    save(tab[["H", "Test", "Data", "Estimate", "CI", "Holm p", "Supports"]], "table_tests",
         "Pre-registered hypothesis tests with Holm correction across all headline tests. CIs are 95\\% bootstrap "
         "intervals; Holm p is the adjusted bootstrap-Wald p-value.", "tab:tests")
    verdicts.to_csv(OUT / "tables" / "table_verdicts.csv", index=False)
    to_latex(verdicts, OUT / "tables" / "table_verdicts.tex",
             "Verdicts on H1--H8 under the decision rules fixed before the experiments.", "tab:verdicts")
    return t


def decide(t: pd.DataFrame) -> pd.DataFrame:
    def n(h, mask=None):
        g = t[t["hypothesis"] == h]
        if mask is not None:
            g = g[mask(g)]
        return int(g["supports"].sum()), len(g)

    syn = lambda g: g["unit"] == "cSBM"  # noqa: E731
    real = lambda g: g["unit"] != "cSBM"  # noqa: E731
    out = []
    s1, _ = n("H1", syn); r1, nr1 = n("H1", real)
    out.append(("H1", f"synthetic {s1}/1; real {r1}/{nr1}", s1 == 1 and r1 >= 2))
    s2, _ = n("H2", syn); r2, nr2 = n("H2", real)
    out.append(("H2", f"synthetic {s2}/1; real {r2}/{nr2} (expected gamma_h > 0)", s2 == 1 and r2 >= 2))
    s3, _ = n("H3", syn)
    out.append(("H3", f"synthetic {s3}/1 (real: exploratory only)", s3 == 1))
    h4 = t[t["hypothesis"] == "H4"]
    ok4 = [m for m in ("GCN", "SAGE") if h4[h4["test"].str.contains(m)]["supports"].all() and
           len(h4[h4["test"].str.contains(m)]) == 2]
    out.append(("H4", f"both corners in the predicted direction for: {', '.join(ok4) or 'none'}", "GCN" in ok4 and len(ok4) >= 2))
    s5, _ = n("H5", syn); r5, nr5 = n("H5", real)
    out.append(("H5", f"synthetic {s5}/1; real {r5}/{nr5}", s5 == 1 or r5 >= 2))
    h6 = t[t["hypothesis"] == "H6"]
    a6 = h6[h6["test"].str.contains("regime A")]; b6 = h6[h6["test"].str.contains("regime B")]
    out.append(("H6", f"regime A worse {int(a6['supports'].sum())}/{len(a6)}; regime B better "
                      f"{int(b6['supports'].sum())}/{len(b6)}", a6["supports"].sum() >= 3 and b6["supports"].sum() >= 3))
    r7, n7 = n("H7")
    out.append(("H7", f"TS - PCTS >= 1 pp and significant in {r7}/{n7} dataset x loss pairs", r7 >= n7 / 2))
    r8, n8 = n("H8")
    out.append(("H8", f"mismatched worse in {r8}/{n8} dataset x rho cells (+ Kendall tau < 1, see Table)", r8 >= n8 / 2))
    v = pd.DataFrame(out, columns=["Hypothesis", "Evidence (Holm-corrected)", "Supported"])
    v["Supported"] = np.where(v["Supported"], "yes", "no")
    return v


# ============================================================================ descriptive tables
def stage_tables(a):
    def _b0():  # E1a summary after TS (GCN, MLP) by rho, averaged over h
        e1 = load("E1a")
        s = e1[e1["calibrator"].isin(["none", "ts"])].groupby(["model", "calibrator", "rho"])[
            ["cw_ece_min_rel", "cw_ece_maj_rel", "gap_true_min", "gap_true_maj", "macro_f1"]].mean().reset_index()
        s["model"] = s["model"].str.upper()
        save(s.rename(columns={"cw_ece_min_rel": "min. rel. cwECE", "cw_ece_maj_rel": "maj. rel. cwECE",
                               "gap_true_min": "gap min.", "gap_true_maj": "gap maj.", "macro_f1": "Macro-F1"}),
             "table_e1a_summary", "Synthetic grid (E1a): means over homophily levels and seeds.", "tab:e1a")

    def _b1():  # Real-data regression by loss (GCN) from the B=100 run of Phase 4, if present
        f = RES / "E3real" / "analysis" / "regression_ts_true_h.csv"
        if f.exists():
            r = pd.read_csv(f)
            r = r[r["coef"].isin(["gamma_r", "gamma_h", "gamma_rh"])]
            r["cell"] = [f"{e:+.2f} [{l:+.2f}, {u:+.2f}]" for e, l, u in zip(r["estimate"], r["ci_low"], r["ci_high"])]
            w = r.pivot_table(index=["dataset", "model", "loss"], columns="coef", values="cell", aggfunc="first").reset_index()
            w["dataset"] = w["dataset"].map(NAMES)
            w.to_csv(OUT / "tables" / "table_regression_by_loss_all.csv", index=False)
            g = w[w["model"].isin(["gcn", "mlp"]) & w["loss"].isin(["ce", "wce", "bs"])].copy()
            g["model"] = g["model"].str.upper(); g["loss"] = g["loss"].str.upper()
            to_latex(g.rename(columns={"gamma_r": "$\\gamma_r$", "gamma_h": "$\\gamma_h$", "gamma_rh": "$\\gamma_{rh}$"}),
                     OUT / "tables" / "table_regression_by_loss.tex",
                     "Calibration regression after TS (E3-real): estimates with 95\\% cluster-bootstrap CIs. "
                     "$\\gamma<0$: over-confident for high covariate values.", "tab:regression")
        else:
            print("  (skip regression-by-loss table: run `analyze.py regression E3real --calibrator ts --B 100` first)")

        reg = pd.read_csv(OUT / "regression_joint.csv") if (OUT / "regression_joint.csv").exists() else None
        if reg is not None:
            k = reg[(reg["variant"].isin(["gcn_h", "gcn_htilde", "gcn_confonly"])) &
                    reg["coef"].isin(["beta", "gamma_r", "gamma_h"])].copy()
            k["cell"] = [f"{e:+.2f} [{l:+.2f}, {u:+.2f}]" for e, l, u in zip(k["estimate"], k["ci_low"], k["ci_high"])]
            w = k.pivot_table(index="dataset", columns=["variant", "coef"], values="cell", aggfunc="first")
            w.columns = [f"{v}:{c}" for v, c in w.columns]
            w = w.reset_index(); w["dataset"] = w["dataset"].map(NAMES)
            keep = ["dataset", "gcn_h:gamma_r", "gcn_htilde:gamma_r", "gcn_h:gamma_h", "gcn_htilde:gamma_h",
                    "gcn_h:beta", "gcn_confonly:beta"]
            w = w[[c for c in keep if c in w]]
            save(w.rename(columns={"dataset": "Dataset", "gcn_h:gamma_r": "$\\gamma_r$ (raw $h$)",
                                   "gcn_htilde:gamma_r": "$\\gamma_r$ (adj.\\ $\\tilde h$)",
                                   "gcn_h:gamma_h": "$\\gamma_h$ (raw)", "gcn_htilde:gamma_h": "$\\gamma_h$ (adj.)",
                                   "gcn_h:beta": "$\\beta$ (full)", "gcn_confonly:beta": "$\\beta$ (conf.\\ only)"}),
                 "table_regression_sensitivity",
                 "Sensitivity of the GCN regression (CE, TS) to the homophily measure, and the confidence slope with "
                 "and without covariates.", "tab:sensitivity")

    def _b2():  # H8 by calibrator + ranking agreement (E4)
        e4 = load("E4")
        rows = []
        for (ds, rho, loss, cal), g in e4[e4["calibrator"] != "none"].pivot_table(
                index=["dataset", "model", "loss", "rho", "seed", "calibrator"], columns="cal_set",
                values=["nll", "minority_recall"]).reset_index().groupby(["dataset", "rho", "loss", "calibrator"]):
            b = boot_mean(g[("nll", "cal_mismatch")] - g[("nll", "cal_match")])
            rr = boot_mean(g[("minority_recall", "cal_mismatch")] - g[("minority_recall", "cal_match")])
            rows.append({"dataset": NAMES.get(ds, ds), "rho": rho, "loss": loss.upper(), "calibrator": cal,
                         "d_nll": b["estimate"], "ci_low": b["ci_low"], "ci_high": b["ci_high"],
                         "d_min_recall": rr["estimate"]})
        h8 = pd.DataFrame(rows)
        h8.to_csv(OUT / "tables" / "table_h8_by_calibrator.csv", index=False)
        piv = h8.pivot_table(index=["dataset", "rho"], columns=["loss", "calibrator"], values="d_nll").round(2)
        piv.columns = [f"{l} {c}" for l, c in piv.columns]
        piv = piv.reset_index()
        to_latex(piv, OUT / "tables" / "table_h8_by_calibrator.tex",
                 "Regime B (E4): change in test NLL when the calibrator is fitted on the training-prior "
                 "(mismatched) instead of the test-prior (matched) calibration set; positive = worse. Means over "
                 "4 models $\\times$ 10 seeds.", "tab:h8", fmt={c: "{:+.2f}" for c in piv.columns})
        tau = pd.read_csv(RES / "E4" / "analysis" / "protocol_rank_agreement.csv") \
            if (RES / "E4" / "analysis" / "protocol_rank_agreement.csv").exists() else None
        if tau is not None:
            ag = tau.groupby(["dataset", "rho"]).agg(mean_tau=("kendall_tau", "mean")).reset_index()
            ag["best_changes"] = tau.groupby(["dataset", "rho"]).apply(
                lambda g: float(np.mean(g["best_match"] != g["best_mismatch"]))).to_numpy()
            ag["dataset"] = ag["dataset"].map(NAMES)
            save(ag.rename(columns={"dataset": "Dataset", "rho": "$\\rho$", "mean_tau": "Mean Kendall $\\tau$",
                                    "best_changes": "Share best changes"}),
                 "table_rank_agreement", "Agreement of calibrator rankings (by test NLL) between matched and "
                 "mismatched calibration sets.", "tab:rank")

    def _b3():  # Decoupling (C4, exploratory): paired contrasts per dataset, GCN and SAGE
        f = RES / "E3real" / "analysis" / "decouple.csv"
        if f.exists():
            d = pd.read_csv(f)
            d = d[d["model"].isin(["gcn", "sage"])]
            key = d["loss"] + "|" + d["calibrator"] + "|" + d["rule"]
            d = d.assign(cfg=key)
            out = []
            for (ds, m), g in d.groupby(["dataset", "model"]):
                p = g.pivot_table(index="seed", columns="cfg", values=["cw_ece_min_rel", "macro_f1", "minority_recall"])
                ref = "ce|dirichlet|balanced"
                for comp in ("wce|ts|argmax", "bs|ts|argmax", "ce|ts|argmax"):
                    row = {"dataset": NAMES[ds], "model": m.upper(), "vs": comp.replace("|", " + ")}
                    for met in ("cw_ece_min_rel", "macro_f1", "minority_recall"):
                        b = boot_mean(p[(met, ref)] - p[(met, comp)])
                        row[f"d_{met}"] = b["estimate"]; row[f"d_{met}_lo"] = b["ci_low"]; row[f"d_{met}_hi"] = b["ci_high"]
                    out.append(row)
            c4 = pd.DataFrame(out)
            c4.to_csv(OUT / "tables" / "table_decouple_contrasts.csv", index=False)
            sh = c4[["dataset", "model", "vs", "d_cw_ece_min_rel", "d_macro_f1", "d_minority_recall"]]
            to_latex(sh.rename(columns={"dataset": "Dataset", "model": "Model", "vs": "Compared with",
                                        "d_cw_ece_min_rel": "$\\Delta$ min.\\ rel.\\ cwECE", "d_macro_f1": "$\\Delta$ Macro-F1",
                                        "d_minority_recall": "$\\Delta$ min.\\ recall"}),
                     OUT / "tables" / "table_decouple_contrasts.tex",
                     "CE + Dirichlet + balanced decision minus each alternative (E3-real, paired over 10 splits). "
                     "Negative $\\Delta$ cwECE = better calibrated.", "tab:decouple",
                     fmt={"$\\Delta$ min.\\ rel.\\ cwECE": "{:+.3f}", "$\\Delta$ Macro-F1": "{:+.3f}",
                          "$\\Delta$ min.\\ recall": "{:+.3f}"})
        else:
            print("  (skip decoupling table: run `analyze.py decouple E3real --models gcn sage` first)")

    def _b4():  # Graph-aware calibrator vs TS / PCTS / Dirichlet (E3real GCN)
        e3 = load("E3real")
        g = e3[(e3["model"] == "gcn") & e3["calibrator"].isin(["ts", "pcts", "dirichlet", "cagcn"])]
        gg = g.groupby(["dataset", "loss", "calibrator"])["cw_ece_min_rel"].median().unstack("calibrator").reset_index()
        gg["dataset"] = gg["dataset"].map(NAMES); gg["loss"] = gg["loss"].str.upper()
        save(gg.rename(columns={"dataset": "Dataset", "loss": "Loss", "ts": "TS", "pcts": "PCTS",
                                "dirichlet": "Dirichlet", "cagcn": "Graph-aware"}),
             "table_graph_aware", "Minority relative cwECE (median over 10 splits) of the graph-aware calibrator "
             "against TS, PCTS and Dirichlet (E3-real, GCN).", "tab:graphaware")
    for nm, (fn, title) in enumerate([(_b0, 'E1a summary after TS (GCN, MLP) by rho, averaged over h'), (_b1, 'Real-data regression by loss (GCN) from the B=100 run of Phase 4, if present'), (_b2, 'H8 by calibrator + ranking agreement (E4)'), (_b3, 'Decoupling (C4, exploratory): paired contrasts per dataset, GCN and SAGE'), (_b4, 'Graph-aware calibrator vs TS / PCTS / Dirichlet (E3real GCN)')]):
        try:
            fn()
        except (Exception, SystemExit):
            import traceback
            print(f"  !! block failed: {title}"); traceback.print_exc()


# ============================================================================ figures
def stage_figures(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "font.family": "serif", "axes.spines.top": False,
                         "axes.spines.right": False})
    fd = OUT / "figures"; fd.mkdir(parents=True, exist_ok=True)

    def done(fig, name):
        fig.savefig(fd / f"{name}.pdf", bbox_inches="tight"); fig.savefig(fd / f"{name}.png", dpi=200, bbox_inches="tight")
        plt.close(fig); print("  wrote", fd / f"{name}.pdf")

    def _b0():  # Fig 1: E1a heatmaps after TS, minority rel cwECE, GCN vs MLP
        e1 = load("E1a")
        ts = e1[e1["calibrator"] == "ts"]
        models = [m for m in ("mlp", "gcn", "sage", "gat") if m in set(ts["model"])]
        pivs = [ts[ts["model"] == m].pivot_table(index="rho", columns="h", values="cw_ece_min_rel", aggfunc="mean")
                for m in models]
        vmax = max(np.nanmax(p.values) for p in pivs)
        fig, axes = plt.subplots(1, len(models), figsize=(2.3 * len(models), 2.4), squeeze=False)
        for ax, m, p in zip(axes[0], models, pivs):
            im = ax.imshow(p.values, origin="lower", cmap="viridis", vmin=0, vmax=vmax, aspect="auto")
            ax.set_xticks(range(p.shape[1]), [f"{v:g}" for v in p.columns]); ax.set_yticks(range(p.shape[0]), [f"{v:g}" for v in p.index])
            ax.set_title(m.upper()); ax.set_xlabel("homophily $h$")
            for i in range(p.shape[0]):
                for j in range(p.shape[1]):
                    ax.text(j, i, f"{p.values[i, j]:.2f}", ha="center", va="center", fontsize=6,
                            color="white" if p.values[i, j] < 0.6 * vmax else "black")
        axes[0][0].set_ylabel(r"imbalance ratio $\rho$")
        fig.colorbar(im, ax=axes[0].tolist(), shrink=0.8, label="minority rel. cwECE")
        done(fig, "fig_e1a_heatmaps")

    def _b1():  # Fig 2: mediated share vs h (GCN, after TS)
        f = RES / "E1a" / "analysis" / "mediation_vs_E1b.csv"
        if not f.exists():
            print("  (skip mediation figure: run `analyze.py mediation E1a E1b` first)")
        if f.exists():
            md = pd.read_csv(f)
            md = md[(md["calibrator"] == "ts") & (md["outcome"] == "cw_ece_min_rel-cw_ece_maj_rel") & (md["rho"] > 1)]
            fig, axes = plt.subplots(1, 2, figsize=(6.4, 2.4), sharey=True)
            for ax, m in zip(axes, ("gcn", "mlp")):
                for rho, g in md[md["model"] == m].groupby("rho"):
                    g = g.sort_values("h")
                    ax.errorbar(g["h"], g["mediated_IE"], yerr=[g["mediated_IE"] - g["ci_low"], g["ci_high"] - g["mediated_IE"]],
                                marker="o", ms=3, capsize=2, lw=1, label=rf"$\rho$={rho:g}")
                ax.axhline(0, color="grey", lw=0.8); ax.set_title(m.upper()); ax.set_xlabel("homophily $h$")
            axes[0].set_ylabel("structure-mediated effect (IE)"); axes[0].legend(frameon=False, fontsize=7)
            done(fig, "fig_mediation")

    def _b2():  # Fig 3: gamma_r by loss and dataset (GCN), from the Phase 4 regression
        f = RES / "E3real" / "analysis" / "regression_ts_true_h.csv"
        if not f.exists():
            print("  (skip gamma figures: run `analyze.py regression E3real --calibrator ts --B 100` first)")
        if f.exists():
            r = pd.read_csv(f)
            for coef, name, lab in (("gamma_r", "fig_gamma_r_by_loss", r"$\gamma_r$ (rarity)"),
                                    ("gamma_h", "fig_gamma_h_gnn_vs_mlp", r"$\gamma_h$ (homophily)")):
                rr = r[r["coef"] == coef]
                if coef == "gamma_r":
                    rr = rr[(rr["model"] == "gcn") & rr["loss"].isin(["ce", "wce", "bs"])]; groups = ["ce", "wce", "bs"]; key = "loss"
                else:
                    rr = rr[rr["model"].isin(["gcn", "sage", "gat", "mlp"]) & (rr["loss"] == "ce")]; groups = ["mlp", "gcn", "sage", "gat"]; key = "model"
                dss = [d for d in REAL_A if d in set(rr["dataset"])]
                fig, ax = plt.subplots(figsize=(6.4, 2.6))
                w = 0.8 / len(groups)
                for k, gname in enumerate(groups):
                    g = rr[rr[key] == gname].set_index("dataset").reindex(dss)
                    x = np.arange(len(dss)) + (k - (len(groups) - 1) / 2) * w
                    ax.errorbar(x, g["estimate"], yerr=[g["estimate"] - g["ci_low"], g["ci_high"] - g["estimate"]],
                                fmt="o", ms=3.5, capsize=2, lw=1, label=gname.upper())
                ax.axhline(0, color="grey", lw=0.8)
                ax.set_xticks(range(len(dss)), [SHORT.get(d, NAMES[d]) for d in dss]); ax.set_ylabel(lab)
                ax.legend(frameon=False, fontsize=7, ncol=len(groups))
                done(fig, name)

    def _b3():  # Fig 4: H6 by regime
        t = pd.read_csv(OUT / "tests_all.csv") if (OUT / "tests_all.csv").exists() else None
        if t is not None:
            h6 = t[t["hypothesis"] == "H6"].copy()
            h6["regime"] = np.where(h6["test"].str.contains("regime A"), "A", "B")
            fig, ax = plt.subplots(figsize=(6.4, 2.4))
            lab = [f"{SHORT.get(u, u)} ({r})" for u, r in zip(h6["unit"], h6["regime"])]
            col = np.where(h6["regime"] == "A", "tab:red", "tab:blue")
            ax.bar(range(len(h6)), h6["estimate"], color=col, alpha=0.75)
            ax.errorbar(range(len(h6)), h6["estimate"], yerr=[h6["estimate"] - h6["ci_low"], h6["ci_high"] - h6["estimate"]],
                        fmt="none", ecolor="black", capsize=2, lw=0.8)
            ax.axhline(0, color="grey", lw=0.8); ax.set_xticks(range(len(h6)), lab, fontsize=7, rotation=30, ha="right")
            ax.set_ylabel("BS minus CE\nminority rel. cwECE")
            done(fig, "fig_h6_regimes")

    def _b4():  # Fig 5: H8 d_nll by calibrator (CE)
        f = OUT / "tables" / "table_h8_by_calibrator.csv"
        if f.exists():
            h8 = pd.read_csv(f)
            h8 = h8[h8["loss"] == "CE"]
            cals = [c for c in ("ts", "pcts", "vs", "dirichlet", "prior_ts", "cagcn") if c in set(h8["calibrator"])]
            cells = h8[["dataset", "rho"]].drop_duplicates().to_records(index=False)
            fig, ax = plt.subplots(figsize=(6.4, 2.6))
            w = 0.8 / len(cals)
            for k, c in enumerate(cals):
                g = h8[h8["calibrator"] == c].set_index(["dataset", "rho"]).reindex([tuple(x) for x in cells])
                ax.bar(np.arange(len(cells)) + (k - (len(cals) - 1) / 2) * w, g["d_nll"], width=w, label=c)
            ax.axhline(0, color="grey", lw=0.8)
            ax.set_xticks(range(len(cells)), [f"{SHORT.get(d, d)}\n" + rf"$\rho$={r:g}" for d, r in cells], fontsize=7)
            ax.set_ylabel(r"$\Delta$ test NLL (mismatched $-$ matched)"); ax.legend(frameon=False, fontsize=7, ncol=len(cals))
            done(fig, "fig_h8_protocol")

    def _b5():  # Fig 6: recall vs minority calibration trade-off (E3real, GCN), plus the decoupled point
        f = RES / "E3real" / "analysis" / "decouple.csv"
        if f.exists():
            d = pd.read_csv(f)
            d = d[d["model"] == "gcn"]
            dss = [x for x in REAL_A if x in set(d["dataset"])]
            fig, axes = plt.subplots(1, len(dss), figsize=(2.6 * len(dss), 2.6), squeeze=False)
            mk = {"ce": "o", "wce": "s", "focal": "^", "bs": "D"}
            cc = {"none": "tab:grey", "ts": "tab:blue", "pcts": "tab:cyan", "vs": "tab:orange", "dirichlet": "tab:green"}
            for ax, ds in zip(axes[0], dss):
                g = d[d["dataset"] == ds].groupby(["loss", "calibrator", "rule"])[["minority_recall", "cw_ece_min_rel"]].median().reset_index()
                for _, r in g[g["rule"] == "argmax"].iterrows():
                    if r["calibrator"] in cc:
                        ax.scatter(np.log10(r["cw_ece_min_rel"]), r["minority_recall"], marker=mk.get(r["loss"], "o"),
                                   color=cc[r["calibrator"]], s=14, alpha=0.8)
                st = g[(g["loss"] == "ce") & (g["calibrator"] == "dirichlet") & (g["rule"] == "balanced")]
                ax.scatter(np.log10(st["cw_ece_min_rel"]), st["minority_recall"], marker="*", s=90, color="black", zorder=5)
                ax.set_title(NAMES[ds], fontsize=8); ax.set_xlabel("min. rel. cwECE (log scale)")
                lo, hi = ax.get_xlim()
                cand = np.array([0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10])
                tk = cand[(np.log10(cand) >= lo - 1e-9) & (np.log10(cand) <= hi + 1e-9)]
                ax.set_xticks(np.log10(tk), [f"{v:g}" for v in tk])
            axes[0][0].set_ylabel("minority recall")
            from matplotlib.lines import Line2D
            handles = [Line2D([], [], marker=m, ls="", color="black", label=l.upper()) for l, m in mk.items()] + \
                      [Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in cc.items()] + \
                      [Line2D([], [], marker="*", ls="", color="black", ms=9, label="CE+Dirichlet+balanced")]
            fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.22))
            done(fig, "fig_tradeoff_decouple")

    def _b6():  # Fig 7: reliability, minority vs majority, Tolokers GCN CE after TS
        e3 = load("E3real").drop_duplicates("run_id")
        sel = e3[(e3["dataset"] == "tolokers") & (e3["model"] == "gcn") & (e3["loss"] == "ce")]
        confs, corr, grp = [], [], []
        for rid in sel["run_id"]:
            fz = RES / "E3real" / "runs" / f"{rid}.npz"
            if not fz.exists():
                continue
            z = np.load(fz); p = z["probs__cal__ts"]; y = z["y"]
            confs.append(p.max(1)); corr.append(p.argmax(1) == y); grp.append(np.isin(y, z["minority"]))
        if confs:
            conf, cor, mino = map(np.concatenate, (confs, corr, grp))
            fig, ax = plt.subplots(figsize=(3.0, 2.8))
            ax.plot([0, 1], [0, 1], ls="--", color="grey", lw=0.8)
            bins = np.linspace(0, 1, 11)
            for m, lab in ((~mino, "majority (true class)"), (mino, "minority (true class)")):
                idx = np.clip(np.digitize(conf[m], bins) - 1, 0, 9)
                xs = [conf[m][idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]
                ys = [cor[m][idx == b].mean() for b in range(10) if (idx == b).sum() >= 20]
                ax.plot(xs, ys, marker="o", ms=3, lw=1.2, label=f"{lab}, n={m.sum()}")
            ax.set_xlabel("confidence"); ax.set_ylabel("accuracy"); ax.legend(frameon=False, fontsize=7)
            ax.set_title("Tolokers, GCN + CE, after TS", fontsize=8)
            done(fig, "fig_reliability_tolokers")
    for nm, (fn, title) in enumerate([(_b0, 'Fig 1: E1a heatmaps after TS, minority rel cwECE, GCN vs MLP'), (_b1, 'Fig 2: mediated share vs h (GCN, after TS)'), (_b2, 'Fig 3: gamma_r by loss and dataset (GCN), from the Phase 4 regression'), (_b3, 'Fig 4: H6 by regime'), (_b4, 'Fig 5: H8 d_nll by calibrator (CE)'), (_b5, 'Fig 6: recall vs minority calibration trade-off (E3real, GCN), plus the decoupled point'), (_b6, 'Fig 7: reliability, minority vs majority, Tolokers GCN CE after TS')]):
        try:
            fn()
        except (Exception, SystemExit):
            import traceback
            print(f"  !! block failed: {title}"); traceback.print_exc()


def main():
    global RES, OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all", "tests", "regression", "tables", "figures"])
    ap.add_argument("--B", type=int, default=200, help="cluster-bootstrap resamples for the joint regression")
    ap.add_argument("--results", default=str(RES), help="results root (for testing)")
    a = ap.parse_args()
    RES = Path(a.results); OUT = RES / "phase5"
    OUT.mkdir(parents=True, exist_ok=True)
    if a.stage in ("all", "regression"):
        stage_regression(a)
    if a.stage in ("all", "tests"):
        stage_tests(a)
    if a.stage in ("all", "tables"):
        stage_tables(a)
    if a.stage in ("all", "figures"):
        stage_figures(a)
    (OUT / "run_info.json").write_text(json.dumps({"B": a.B, "B_run": B_RUN}, indent=1))
    print("\nPhase 5 outputs in", OUT)


if __name__ == "__main__":
    main()
