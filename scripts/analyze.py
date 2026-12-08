"""Analysis of experiment results (Phase 3 'Attribution analysis'). Read-only on results/.

Subcommands (outputs go to results/<EXP>/analysis/):
  summary    EXP             median table by model x rho (and h), per calibrator
  factorial  EXP             Y = mu + a log(rho) + b h + c log(rho) h with seed-bootstrap CIs (synthetic)
  heatmaps   EXP             rho x h heatmaps per model (synthetic)
  mediation  CTRL NAT        structure-mediated rarity effect: E1a (controlled) vs E1b (natural)
  regression EXP             node-level calibration regression + cluster bootstrap (Algorithm 2)
  reliability EXP            reliability diagrams for minority / majority x low / high homophily

Examples
  python scripts/analyze.py summary E1a
  python scripts/analyze.py factorial E1a --calibrator none
  python scripts/analyze.py heatmaps E1a
  python scripts/analyze.py mediation E1a E1b
  python scripts/analyze.py regression E1a --group model rho h --B 200
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calib_gnn import attribution  # noqa: E402
from calib_gnn.pipeline import collect_metrics  # noqa: E402

RES = ROOT / "results"
SUMMARY_COLS = ["minority_pred_count", "macro_f1", "balanced_accuracy", "minority_recall", "ece",
                "cw_ece_min", "cw_ece_min_x_null", "cw_ece_min_rel", "cw_ece_maj_rel", "gap_true_min",
                "gap_true_maj", "gap_pred_min", "gap_pred_maj", "nll", "epochs_run"]
# cw_ece_min (raw) is kept for reference but is NOT comparable across rho (prevalence-bounded).
OUTCOMES = ["cw_ece_min_rel", "cw_ece_maj_rel", "cw_ece_min_x_null", "gap_true_min", "gap_true_maj",
            "gap_pred_min", "nll", "ece"]


def _enrich(df: pd.DataFrame, exp: str) -> pd.DataFrame:
    """Add prevalence-relative class-wise ECE for runs made before it was logged
    (recomputed exactly from the stored test probabilities) and the ratio to the null band."""
    from calib_gnn import metrics
    if "cw_ece_min_rel" not in df or df["cw_ece_min_rel"].isna().any():
        cache = RES / exp / "analysis" / "derived_relative.csv"
        if cache.exists():
            der = pd.read_csv(cache)
        else:
            rows = []
            for rid in df["run_id"].unique():
                f = RES / exp / "runs" / f"{rid}.npz"
                if not f.exists():
                    continue
                z = np.load(f)
                y, mino = z["y"], list(z["minority"])
                maj = [c for c in range(z[[k for k in z.files if k.startswith("probs__")][0]].shape[1]) if c not in mino]
                for k in z.files:
                    if k.startswith("probs__"):
                        _, cs, cal = k.split("__")
                        rows.append({"run_id": rid, "cal_set": cs, "calibrator": cal,
                                     "cw_ece_min_rel": metrics.classwise_ece_relative(z[k], y, classes=mino),
                                     "cw_ece_maj_rel": metrics.classwise_ece_relative(z[k], y, classes=maj),
                                     "prev_min": float(np.mean(np.isin(y, mino)))})
            der = pd.DataFrame(rows)
            (RES / exp / "analysis").mkdir(parents=True, exist_ok=True)
            der.to_csv(cache, index=False)
        df = df.drop(columns=[c for c in ("cw_ece_min_rel", "cw_ece_maj_rel", "prev_min") if c in df], errors="ignore")
        df = df.merge(der, on=["run_id", "cal_set", "calibrator"], how="left")
    if "cw_ece_min_null_p95" in df:
        df["cw_ece_min_x_null"] = df["cw_ece_min"] / df["cw_ece_min_null_p95"]
    return df


def load(exp: str) -> pd.DataFrame:
    d = RES / exp
    df = collect_metrics(d)
    if df.empty:
        sys.exit(f"No results in {d}")
    return _enrich(df, exp)


def outdir(exp: str) -> Path:
    p = RES / exp / "analysis"
    p.mkdir(parents=True, exist_ok=True)
    return p


def pd_print(df: pd.DataFrame) -> None:
    with pd.option_context("display.width", 200, "display.max_columns", 40, "display.max_rows", 400):
        print(df.to_string())


# ----------------------------------------------------------------------------- summary
def cmd_summary(a):
    df = load(a.exp)
    keys = ["model"] + (["loss"] if df["loss"].nunique() > 1 else []) + ["rho"] + \
        (["h"] if df["dataset"].eq("csbm").all() and (a.by_h or df["h"].nunique() <= 2) else [])
    if not df["dataset"].eq("csbm").all():
        keys = ["dataset", "model", "loss", "rho"]
    cols = [c for c in SUMMARY_COLS if c in df.columns]
    for cal, g in df.groupby("calibrator"):
        if a.calibrator and cal != a.calibrator:
            continue
        if "cal_set" in g and g["cal_set"].nunique() > 1:
            g = g[g["cal_set"] == "cal_match"]
        t = g.groupby(keys)[cols].median().round(4)
        t.insert(0, "n_runs", g.groupby(keys).size())
        print(f"\n=== {a.exp} | calibrator = {cal} | medians over seeds ===")
        pd_print(t)
        t.to_csv(outdir(a.exp) / f"summary_{cal}.csv")
    nan_share = df.groupby("rho")["gap_pred_min"].apply(lambda s: s.isna().mean()).round(3)
    print("\nShare of runs with NO minority predictions (gap_pred_min undefined), by rho:")
    pd_print(nan_share.to_frame("share_undefined"))


# ----------------------------------------------------------------------------- factorial
def cmd_factorial(a):
    df = load(a.exp)
    df = df[df["calibrator"] == a.calibrator]
    rows = []
    for model, g in df.groupby("model"):
        for out in OUTCOMES:
            if out not in g:
                continue
            n_nan = int(g[out].isna().sum())
            eff = attribution.factorial_effects(g[["rho", "h", "seed", out]], out, B=a.B)
            for _, r in eff.iterrows():
                rows.append({"model": model, "outcome": out, "dropped_nan_runs": n_nan, **r.to_dict()})
    res = pd.DataFrame(rows)
    res.to_csv(outdir(a.exp) / f"factorial_{a.calibrator}.csv", index=False)
    show = res[res["term"] != "mu"].copy()
    for c in ("estimate", "ci_low", "ci_high"):
        show[c] = show[c].map(lambda v: f"{v:+.4f}")
    print(f"\n=== {a.exp} factorial effects (calibrator={a.calibrator}); a = log(rho), b = h, c = interaction ===")
    pd_print(show.set_index(["model", "outcome", "term"]))


# ----------------------------------------------------------------------------- heatmaps
def cmd_heatmaps(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    df = load(a.exp)
    df = df[df["calibrator"] == a.calibrator]
    models = [m for m in ["mlp", "gcn", "sage", "gat"] if m in set(df["model"])]
    for out in a.outcomes:
        fig, axes = plt.subplots(1, len(models), figsize=(3.2 * len(models), 3.0), squeeze=False)
        piv_all = [df[df["model"] == m].pivot_table(index="rho", columns="h", values=out, aggfunc="mean")
                   for m in models]
        vmax = np.nanmax([np.nanmax(np.abs(p.values)) for p in piv_all]) or 1.0
        signed = out.startswith("gap")
        cmap = "RdBu_r" if signed else "viridis"
        vmin = -vmax if signed else 0.0
        for ax, m, piv in zip(axes[0], models, piv_all):
            im = ax.imshow(piv.values, origin="lower", cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            ax.set_xticks(range(piv.shape[1]), [f"{v:g}" for v in piv.columns])
            ax.set_yticks(range(piv.shape[0]), [f"{v:g}" for v in piv.index])
            ax.set_xlabel("homophily h")
            ax.set_title(m.upper(), fontsize=10)
            for i in range(piv.shape[0]):
                for j in range(piv.shape[1]):
                    v = piv.values[i, j]
                    if np.isfinite(v):
                        ax.text(j, i, f"{v:.3f}", ha="center", va="center", fontsize=6.5,
                                color=("white" if abs(v) > 0.6 * vmax else "black") if signed
                                else ("white" if v < 0.6 * vmax else "black"))
        axes[0][0].set_ylabel("imbalance ratio rho")
        fig.colorbar(im, ax=axes[0].tolist(), shrink=0.85, label=out)
        fig.suptitle(f"{a.exp}: mean {out} over seeds (calibrator = {a.calibrator})", fontsize=10, y=1.06)
        path = outdir(a.exp) / f"heatmap_{out}_{a.calibrator}.png"
        fig.savefig(path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("wrote", path)


# ----------------------------------------------------------------------------- mediation
def cmd_mediation(a):
    ctrl, nat = load(a.ctrl), load(a.nat)
    rng = np.random.default_rng(0)
    pairs = [("cw_ece_min_rel", "cw_ece_maj_rel"), ("gap_true_min", "gap_true_maj")]
    rows = []
    for model in sorted(set(ctrl["model"]) & set(nat["model"])):
        for cal in sorted(set(ctrl["calibrator"]) & set(nat["calibrator"])):
            c0 = ctrl[(ctrl["model"] == model) & (ctrl["calibrator"] == cal)]
            n0 = nat[(nat["model"] == model) & (nat["calibrator"] == cal)]
            for ymin, ymaj in pairs:
                for (rho, h), gc in c0.groupby(["rho", "h"]):
                    gn = n0[(n0["rho"] == rho) & (n0["h"] == h)]
                    if gn.empty:
                        continue
                    dc = (gc[ymin] - gc[ymaj]).to_numpy()
                    dn = (gn[ymin] - gn[ymaj]).to_numpy()
                    boots = [rng.choice(dn, len(dn)).mean() - rng.choice(dc, len(dc)).mean() for _ in range(a.B)]
                    lo, hi = np.percentile(boots, [2.5, 97.5])
                    rows.append({"model": model, "calibrator": cal, "outcome": f"{ymin}-{ymaj}", "rho": rho, "h": h,
                                 "direct_controlled": dc.mean(), "total_natural": dn.mean(),
                                 "mediated_IE": dn.mean() - dc.mean(), "ci_low": lo, "ci_high": hi,
                                 "excludes_zero": bool(lo > 0 or hi < 0)})
    res = pd.DataFrame(rows)
    res.to_csv(outdir(a.ctrl) / f"mediation_vs_{a.nat}.csv", index=False)
    res["share_mediated"] = np.where(res["total_natural"].abs() > 1e-9, res["mediated_IE"] / res["total_natural"], np.nan)
    for cal in a.calibrators:
        print(f"\n=== Mediation: {a.nat} (path open) minus {a.ctrl} (path closed); rho > 1; calibrator={cal} ===")
        pd_print(res[(res["rho"] > 1) & (res["calibrator"] == cal)].drop(columns="calibrator").round(4)
                 .set_index(["model", "outcome", "rho", "h"]))


# ----------------------------------------------------------------------------- regression
def _node_tables(exp: str, calibrator: str, cal_set: str, view: str, hvar: str):
    meta = load(exp).drop_duplicates("run_id").set_index("run_id")
    for f in sorted((RES / exp / "runs").glob("*.npz")):
        rid = f.stem
        if rid not in meta.index:
            continue
        z = np.load(f)
        key = f"probs__{cal_set}__{calibrator}"
        if key not in z.files:
            continue
        df = attribution.build_node_table(z[key], z["y"], z[hvar], z["deg"], z["prior_r"],
                                          seed=int(meta.loc[rid, "seed"]), view=view)
        for col in ("dataset", "model", "loss", "rho", "h"):
            df[col] = meta.loc[rid, col]
        yield df


def cmd_regression(a):
    cal_set = a.cal_set or ("cal" if a.exp != "E4" else "cal_match")
    tabs = list(_node_tables(a.exp, a.calibrator, cal_set, a.view, a.hvar))
    if not tabs:
        sys.exit("No node tables found (check --calibrator / --cal-set).")
    allnodes = pd.concat(tabs, ignore_index=True)
    rows = []
    for keys, g in allnodes.groupby(a.group):
        if g["r"].nunique() < 2:
            continue  # rarity constant (e.g. rho = 1): gamma_r not identifiable
        out = attribution.cluster_bootstrap(g, B=a.B, seed=0)
        keys = keys if isinstance(keys, tuple) else (keys,)
        for _, r in out.iterrows():
            rows.append({**dict(zip(a.group, keys)), **r.to_dict(), "n_nodes": len(g),
                         "dropped_share": out.attrs.get("dropped_share", np.nan)})
    res = pd.DataFrame(rows)
    name = f"regression_{a.calibrator}_{a.view}_{a.hvar}.csv"
    res.to_csv(outdir(a.exp) / name, index=False)
    show = res[res["coef"].isin(["beta", "gamma_r", "gamma_h", "gamma_rh"])].copy()
    print(f"\n=== {a.exp}: calibration regression (calibrator={a.calibrator}, view={a.view}, h={a.hvar}) ===")
    print("gamma > 0: under-confident for high covariate; gamma < 0: over-confident. beta = 1 if globally calibrated.")
    pd_print(show.round(4).set_index(a.group + ["coef"]))


# ----------------------------------------------------------------------------- reliability
def cmd_reliability(a):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    meta = load(a.exp).drop_duplicates("run_id").set_index("run_id")
    sel = meta[(meta["model"] == a.model) & (meta["rho"] == a.rho)]
    if "h" in sel and a.h is not None:
        sel = sel[sel["h"] == a.h]
    conf_c, corr_c, grp_c = [], [], []
    cal_set = "cal" if a.exp != "E4" else "cal_match"
    for rid in sel.index:
        f = RES / a.exp / "runs" / f"{rid}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        p = z[f"probs__{cal_set}__{a.calibrator}"]
        y, h = z["y"], z["h"]
        mino = np.isin(y, z["minority"])
        hi = h >= np.nanmedian(h)
        conf_c.append(p.max(1)); corr_c.append(p.argmax(1) == y)
        grp_c.append(np.where(mino, "minority", "majority").astype(object) + np.where(hi, " / high h", " / low h"))
    conf, corr, grp = map(np.concatenate, (conf_c, corr_c, grp_c))
    fig, ax = plt.subplots(figsize=(4.2, 4.0))
    ax.plot([0, 1], [0, 1], color="grey", lw=1, ls="--")
    bins = np.linspace(0, 1, 11)
    for gname in sorted(set(grp)):
        m = grp == gname
        idx = np.clip(np.digitize(conf[m], bins) - 1, 0, 9)
        xs, ys = [], []
        for b in range(10):
            s = idx == b
            if s.sum() >= 10:
                xs.append(conf[m][s].mean()); ys.append(corr[m][s].mean())
        ax.plot(xs, ys, marker="o", ms=3, lw=1.4, label=f"{gname} (n={m.sum()})")
    ax.set_xlabel("confidence"); ax.set_ylabel("accuracy")
    ax.set_title(f"{a.exp} {a.model.upper()} rho={a.rho:g}" + (f" h={a.h:g}" if a.h is not None else "") +
                 f" [{a.calibrator}]", fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    path = outdir(a.exp) / f"reliability_{a.model}_rho{a.rho:g}_h{a.h}_{a.calibrator}.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    print("wrote", path)


# ----------------------------------------------------------------------------- tradeoff (RQ3)
def cmd_tradeoff(a):
    """Loss x calibrator: minority recall vs minority calibration. CE rows come from the
    base experiment (E1a) for the same cells and seeds, since E3syn reuses them."""
    df = load(a.exp)
    synthetic = df["dataset"].eq("csbm").all()
    if a.base and synthetic and (RES / a.base / "runs").exists():
        base = load(a.base)
        cells = df[["rho", "h"]].drop_duplicates()
        base = base.merge(cells, on=["rho", "h"])
        base = base[(base["loss"] == "ce") & base["seed"].isin(df["seed"].unique())]
        df = pd.concat([base, df], ignore_index=True)
    if a.models:
        df = df[df["model"].isin(a.models)]
    cols = ["minority_recall", "minority_pred_count", "macro_f1", "cw_ece_min_rel", "cw_ece_maj_rel",
            "gap_pred_min", "gap_true_min", "gap_true_maj", "ece", "nll"]
    if "cal_set" in df and df["cal_set"].nunique() > 1:
        df = df[df["cal_set"] == "cal_match"]
    keys = (["model", "rho", "h"] if synthetic else ["dataset", "model"]) + ["loss", "calibrator"]
    cols = [c for c in cols if c in df]
    t = df.groupby(keys)[cols].median()
    t.insert(0, "n_runs", df.groupby(keys).size())
    loss_order = {"ce": 0, "wce": 1, "focal": 2, "bs": 3}
    cal_order = {"none": 0, "ts": 1, "pcts": 2, "vs": 3, "dirichlet": 4, "prior_ts": 5, "cagcn": 6}
    t = t.reset_index()
    t["_l"], t["_c"] = t["loss"].map(loss_order), t["calibrator"].map(cal_order)
    t = t.sort_values(keys[:-2] + ["_l", "_c"]).drop(columns=["_l", "_c"]).set_index(keys)
    t.to_csv(outdir(a.exp) / "tradeoff.csv")
    print(f"\n=== RQ3 trade-off ({a.exp}{' + CE from ' + a.base if synthetic and a.base else ''}); medians over seeds ===")
    print("Read: does a loss raise minority_recall, what does it do to cw_ece_min_rel / gap_pred_min,")
    print("and does a calibrator bring calibration back without changing recall (TS/PCTS cannot; VS/Dirichlet can)?")
    pd_print(t.round(3))


# ----------------------------------------------------------------------------- protocol (RQ4, H6, H8)
def _boot_mean_ci(x, B=1000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) < 2:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = [rng.choice(x, len(x)).mean() for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return x.mean(), lo, hi


def cmd_protocol(a):
    from scipy.stats import kendalltau
    df = load(a.exp)
    run_keys = ["dataset", "model", "loss", "rho", "seed"]
    # H8: paired difference, mismatched minus matched calibration set, same trained model
    piv = df.pivot_table(index=run_keys + ["calibrator"], columns="cal_set",
                         values=["nll", "cw_ece_min_rel", "ece", "macro_f1", "minority_recall"])
    rows = []
    for (ds, rho, loss, cal), g in piv.reset_index().groupby(["dataset", "rho", "loss", "calibrator"]):
        row = {"dataset": ds, "rho": rho, "loss": loss, "calibrator": cal, "n_runs": len(g)}
        for m in ("nll", "cw_ece_min_rel", "ece", "macro_f1", "minority_recall"):
            d = g[(m, "cal_mismatch")] - g[(m, "cal_match")]
            est, lo, hi = _boot_mean_ci(d, a.B)
            row[f"d_{m}"], row[f"d_{m}_lo"], row[f"d_{m}_hi"] = est, lo, hi
        rows.append(row)
    h8 = pd.DataFrame(rows)
    h8.to_csv(outdir(a.exp) / "protocol_h8.csv", index=False)
    show = h8[h8["calibrator"] != "none"][["dataset", "rho", "loss", "calibrator", "n_runs", "d_nll", "d_nll_lo",
                                           "d_nll_hi", "d_cw_ece_min_rel", "d_macro_f1", "d_minority_recall"]]
    print(f"\n=== H8 ({a.exp}): mismatched (training-prior) minus matched (test-prior) calibration set ===")
    print("Positive d_nll = the mismatched calibration set gives worse test NLL. Same trained model; paired.")
    pd_print(show.round(4).set_index(["dataset", "rho", "loss", "calibrator"]))

    # Rank agreement of calibrators (by test NLL) between the two calibration sets
    taus = []
    for keys, g in df[df["calibrator"] != "none"].groupby(run_keys):
        m = g[g["cal_set"] == "cal_match"].set_index("calibrator")["nll"]
        mm = g[g["cal_set"] == "cal_mismatch"].set_index("calibrator")["nll"]
        common = m.index.intersection(mm.index)
        if len(common) >= 3:
            taus.append({**dict(zip(run_keys, keys)), "kendall_tau": kendalltau(m[common], mm[common])[0],
                         "best_match": m[common].idxmin(), "best_mismatch": mm[common].idxmin()})
    tau = pd.DataFrame(taus)
    tau.to_csv(outdir(a.exp) / "protocol_rank_agreement.csv", index=False)
    print("\n=== Calibrator ranking agreement (Kendall tau, by test NLL); 1 = identical ranking ===")
    agg = tau.groupby(["dataset", "rho"]).agg(mean_tau=("kendall_tau", "mean"),
                                              share_tau_below_1=("kendall_tau", lambda t: float(np.mean(t < 0.999))),
                                              share_best_changes=("best_match", "size"))
    agg["share_best_changes"] = tau.groupby(["dataset", "rho"]).apply(
        lambda g: float(np.mean(g["best_match"] != g["best_mismatch"])))
    pd_print(agg.round(3))
    print("Most often best calibrator (matched set):")
    pd_print(tau.groupby("dataset")["best_match"].agg(lambda s: s.value_counts().idxmax()).to_frame())

    # H6: Balanced Softmax minus CE on minority relative cwECE, by regime
    def bs_minus_ce(d, regime):
        d = d[(d["calibrator"] == "none")]
        if "cal_set" in d and d["cal_set"].nunique() > 1:
            d = d[d["cal_set"] == "cal_match"]
        k = ["dataset", "model", "rho", "seed"]
        p = d[d["loss"].isin(["ce", "bs"])].pivot_table(index=k, columns="loss", values="cw_ece_min_rel").dropna()
        out = []
        for ds, g in p.reset_index().groupby("dataset"):
            est, lo, hi = _boot_mean_ci(g["bs"] - g["ce"], a.B)
            out.append({"regime": regime, "dataset": ds, "bs_minus_ce": est, "ci_low": lo, "ci_high": hi,
                        "n_pairs": len(g)})
        return out
    h6 = bs_minus_ce(df, "B")
    if a.regime_a:
        h6 += bs_minus_ce(load(a.regime_a), "A")
    h6 = pd.DataFrame(h6)
    h6.to_csv(outdir(a.exp) / "protocol_h6.csv", index=False)
    print("\n=== H6: Balanced Softmax minus CE, minority relative cwECE, uncalibrated ===")
    print("H6 predicts > 0 (worse) in regime A and < 0 (better) in regime B.")
    pd_print(h6.round(4).set_index(["regime", "dataset"]))


# ----------------------------------------------------------------------------- decouple (C4 candidate)
def cmd_decouple(a):
    """Keep calibrated probabilities, change only the DECISION: yhat = argmax_k p_k / prior_k
    (post-hoc logit adjustment, Menon et al. 2021). Class-wise calibration of p is untouched;
    recall and top-label reliability of the decided class change."""
    from calib_gnn import metrics as M
    from sklearn.metrics import f1_score
    meta = load(a.exp).drop_duplicates("run_id").set_index("run_id")
    rows = []
    for f in sorted((RES / a.exp / "runs").glob("*.npz")):
        rid = f.stem
        if rid not in meta.index:
            continue
        info = meta.loc[rid]
        if a.models and info["model"] not in a.models:
            continue
        z = np.load(f)
        y, mino = z["y"], list(z["minority"])
        prior = np.asarray(z["prior_r"], float)
        C = len(prior)
        for key in z.files:
            if not key.startswith("probs__"):
                continue
            _, cs, cal = key.split("__")
            if cs == "cal_mismatch":
                continue
            p = z[key].astype(float)
            for rule in ("argmax", "balanced"):
                pred = p.argmax(1) if rule == "argmax" else (p / np.clip(prior, 1e-12, None)).argmax(1)
                conf = p[np.arange(len(y)), pred]
                correct = (pred == y).astype(float)
                is_min = np.isin(pred, mino)
                rec = [np.mean(pred[y == k] == k) for k in mino if np.any(y == k)]
                rows.append({"run_id": rid, "dataset": info["dataset"], "model": info["model"], "loss": info["loss"],
                             "rho": info["rho"], "h": info["h"], "seed": info["seed"], "calibrator": cal, "rule": rule,
                             "macro_f1": f1_score(y, pred, labels=list(range(C)), average="macro", zero_division=0),
                             "minority_recall": float(np.mean(rec)) if rec else np.nan,
                             "minority_pred_count": int(is_min.sum()),
                             "cw_ece_min_rel": M.classwise_ece_relative(p, y, classes=mino),
                             "decided_ece": M._binned_gap(conf, correct, 15, False),
                             "decided_gap_min": float(np.mean(conf[is_min] - correct[is_min])) if is_min.any() else np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(outdir(a.exp) / "decouple.csv", index=False)
    keys = (["model", "rho", "h"] if res["dataset"].eq("csbm").all() else ["dataset", "model"]) + ["loss", "calibrator", "rule"]
    t = res.groupby(keys)[["minority_recall", "minority_pred_count", "macro_f1", "cw_ece_min_rel",
                           "decided_ece", "decided_gap_min"]].median()
    print(f"\n=== C4 candidate ({a.exp}): calibrate, then decide with argmax p/prior ('balanced') vs argmax ===")
    print("cw_ece_min_rel is a property of the probabilities, so it is identical for both rules.")
    print("decided_ece / decided_gap_min: reliability of the confidence attached to the decided class.")
    pd_print(t.round(3))


# ----------------------------------------------------------------------------- selection (check 9)
def cmd_selection(a):
    base, alt = load(a.base), load(a.alt)
    cells = alt[["model", "rho", "h"]].drop_duplicates()
    base = base.merge(cells, on=["model", "rho", "h"])
    base = base[base["seed"].isin(alt["seed"].unique())]
    rows = []
    for (model, cal), g_alt in alt.groupby(["model", "calibrator"]):
        g_base = base[(base["model"] == model) & (base["calibrator"] == cal)]
        for out in ["gap_true_min", "gap_true_maj", "cw_ece_min_rel", "ece"]:
            e_b = attribution.factorial_effects(g_base[["rho", "h", "seed", out]], out, B=a.B).set_index("term")
            e_a = attribution.factorial_effects(g_alt[["rho", "h", "seed", out]], out, B=a.B).set_index("term")
            for term in ("a_log_rho", "b_h"):
                rows.append({"model": model, "calibrator": cal, "outcome": out, "term": term,
                             "macro_f1_selection": e_b.loc[term, "estimate"], "nll_selection": e_a.loc[term, "estimate"],
                             "same_sign": bool(np.sign(e_b.loc[term, "estimate"]) == np.sign(e_a.loc[term, "estimate"])),
                             "both_significant": bool(e_b.loc[term, "excludes_zero"] and e_a.loc[term, "excludes_zero"])})
        for out in ["macro_f1", "ece", "gap_true_maj"]:
            rows.append({"model": model, "calibrator": cal, "outcome": out, "term": "median_level",
                         "macro_f1_selection": g_base[out].median(), "nll_selection": g_alt[out].median()})
    res = pd.DataFrame(rows)
    res.to_csv(outdir(a.alt) / "selection_check9.csv", index=False)
    print(f"\n=== Check 9: checkpoint selection, {a.base} (Macro-F1) vs {a.alt} (NLL), same cells and seeds ===")
    print("Pass criterion: sign of a (rarity) and b (homophily) unchanged.")
    pd_print(res.round(4).set_index(["model", "calibrator", "outcome", "term"]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("summary"); s.add_argument("exp"); s.add_argument("--calibrator"); s.add_argument("--by-h", action="store_true")
    s = sub.add_parser("factorial"); s.add_argument("exp"); s.add_argument("--calibrator", default="none"); s.add_argument("--B", type=int, default=1000)
    s = sub.add_parser("heatmaps"); s.add_argument("exp"); s.add_argument("--calibrator", default="none")
    s.add_argument("--outcomes", nargs="*", default=["cw_ece_min_rel", "gap_true_min", "gap_true_maj", "macro_f1", "minority_pred_count"])
    s = sub.add_parser("mediation"); s.add_argument("ctrl"); s.add_argument("nat"); s.add_argument("--B", type=int, default=1000)
    s.add_argument("--calibrators", nargs="*", default=["none", "ts"])
    s = sub.add_parser("regression"); s.add_argument("exp"); s.add_argument("--calibrator", default="none")
    s.add_argument("--cal-set"); s.add_argument("--view", default="true", choices=["true", "pred"])
    s.add_argument("--hvar", default="h", choices=["h", "h_tilde"]); s.add_argument("--B", type=int, default=200)
    s.add_argument("--group", nargs="*", default=["dataset", "model", "loss"])
    s = sub.add_parser("reliability"); s.add_argument("exp"); s.add_argument("--model", default="gcn")
    s.add_argument("--rho", type=float, default=10); s.add_argument("--h", type=float); s.add_argument("--calibrator", default="none")
    s = sub.add_parser("protocol"); s.add_argument("exp"); s.add_argument("--regime-a", default="E3real")
    s.add_argument("--B", type=int, default=1000)
    s = sub.add_parser("decouple"); s.add_argument("exp"); s.add_argument("--models", nargs="*", default=["gcn"])
    s = sub.add_parser("tradeoff"); s.add_argument("exp"); s.add_argument("--base", default="E1a")
    s.add_argument("--models", nargs="*", default=["gcn"])
    s = sub.add_parser("selection"); s.add_argument("base"); s.add_argument("alt"); s.add_argument("--B", type=int, default=500)
    a = ap.parse_args()
    {"protocol": cmd_protocol, "decouple": cmd_decouple, "tradeoff": cmd_tradeoff, "selection": cmd_selection, "summary": cmd_summary, "factorial": cmd_factorial, "heatmaps": cmd_heatmaps, "mediation": cmd_mediation,
     "regression": cmd_regression, "reliability": cmd_reliability}[a.cmd](a)


if __name__ == "__main__":
    main()
