"""Reviewer-requested analyses (revision round 1). Reads existing results only; no retraining.

Stages (each writes CSV + LaTeX to results/revision/ and prints a summary):
  raw        C2  raw vs relative class-wise ECE (E1a by rho; E3real by dataset)
  tests      C3  supplementary table of all 53 headline tests (from phase5 tests_all.csv)
  mediation  C4  mediated share with bootstrap CI + realised degree/homophily of both synthetic modes
  regression C5  alpha/beta + rarity/homophily CIs under three resampling schemes
  trueprob   C6  top-label gap vs probability given to the true minority class (E1a, GCN, CE, TS)
  matched    C7  loss x calibrator x decision-rule grid with absolute metrics (E3real, GCN)
  calsets    C9  total and per-class sizes of matched / mismatched calibration sets (E4)
  trueprob_real C6  same as trueprob, on the five regime A real graphs (GCN; CE, wCE, BS; TS, Dirichlet)

Usage:  python scripts/revision.py all            (or one stage name)
        python scripts/revision.py regression --B 300
"""
import argparse
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from calib_gnn import attribution, config, datasets, metrics, structure, synthetic  # noqa: E402
import phase5  # noqa: E402

RES = ROOT / "results"
OUT = RES / "revision"
OUT.mkdir(parents=True, exist_ok=True)
NAMES = phase5.NAMES
REAL_A = phase5.REAL_A
REAL_B = ["chameleon_filtered", "citeseer", "cora", "pubmed", "squirrel_filtered"]


def save(df: pd.DataFrame, name: str, floatfmt: str = "%.3f"):
    df.to_csv(OUT / f"{name}.csv", index=False)
    (OUT / f"{name}.tex").write_text(df.to_latex(index=False, float_format=lambda v: floatfmt % v, escape=True))
    print(f"\n=== {name} ===")
    with pd.option_context("display.width", 200, "display.max_columns", 30, "display.max_rows", 200):
        print(df.to_string(index=False))


def ci(x, B=4000, seed=0):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    bs = [rng.choice(x, len(x)).mean() for _ in range(B)]
    lo, hi = np.percentile(bs, [2.5, 97.5])
    return x.mean(), lo, hi


# ============================================================================ C2 raw vs relative
def stage_raw(a):
    d = phase5.load("E1a")
    d = d[(d["calibrator"] == "ts") & (d["model"].isin(["gcn", "mlp"]))]
    g = d.groupby(["model", "rho"])[["cw_ece_min", "cw_ece_maj", "cw_ece_min_rel", "cw_ece_maj_rel"]].mean().reset_index()
    save(g, "C2_raw_vs_relative_E1a")
    r = phase5.load("E3real")
    r = r[(r["model"] == "gcn") & (r["loss"].isin(["ce", "wce"])) & (r["calibrator"].isin(["ts", "dirichlet"]))]
    g2 = r.groupby(["dataset", "loss", "calibrator"])[["cw_ece_min", "cw_ece_min_rel", "cw_ece_maj", "cw_ece_maj_rel"]].median().reset_index()
    g2["dataset"] = g2["dataset"].map(NAMES)
    save(g2, "C2_raw_vs_relative_E3real")


# ============================================================================ C3 test table
def stage_tests(a):
    f = phase5.OUT / "tests_all.csv"
    if not f.exists():
        print("  tests_all.csv missing: run `python scripts/phase5.py tests` first"); return
    t = pd.read_csv(f)
    print("  columns in tests_all.csv:", list(t.columns))
    keep = [c for c in ["h", "family", "unit", "est", "ci_lo", "ci_hi", "p", "p_holm", "reject", "expected_sign", "note"] if c in t.columns]
    save(t[keep], "C3_all_tests")


# ============================================================================ C4 mediation
def stage_mediation(a):
    c, n = phase5.load("E1a"), phase5.load("E1b")
    rows = []
    for model in ["gcn", "mlp"]:
        c0 = c[(c["model"] == model) & (c["calibrator"] == "ts")]
        n0 = n[(n["model"] == model) & (n["calibrator"] == "ts")]
        for (rho, h), gc in c0.groupby(["rho", "h"]):
            if rho == 1:
                continue
            gn = n0[(n0["rho"] == rho) & (n0["h"] == h)]
            if gn.empty:
                continue
            dc = (gc["cw_ece_min_rel"] - gc["cw_ece_maj_rel"]).to_numpy()
            dn = (gn["cw_ece_min_rel"] - gn["cw_ece_maj_rel"]).to_numpy()
            rng = np.random.default_rng(0)
            ie_b, sh_b = [], []
            for _ in range(a.B):
                bn, bc = rng.choice(dn, len(dn)).mean(), rng.choice(dc, len(dc)).mean()
                ie_b.append(bn - bc)
                sh_b.append((bn - bc) / bn if abs(bn) > 1e-9 else np.nan)
            sh_b = np.array(sh_b)
            rows.append({"model": model, "rho": rho, "h": h, "n_ctrl": len(dc), "n_nat": len(dn),
                         "direct_controlled": dc.mean(), "total_natural": dn.mean(),
                         "IE": dn.mean() - dc.mean(), "IE_lo": np.percentile(ie_b, 2.5), "IE_hi": np.percentile(ie_b, 97.5),
                         "share": (dn.mean() - dc.mean()) / dn.mean(),
                         "share_lo": np.nanpercentile(sh_b, 2.5), "share_hi": np.nanpercentile(sh_b, 97.5)})
    save(pd.DataFrame(rows), "C4_mediation_share")

    # realised structure of the generated graphs (same seeds as the runs)
    cfg = config.load_config()
    kw = dict(cfg["synthetic"])
    seeds_c = sorted(c["seed"].unique())[:a.struct_seeds]
    srows = []
    for mode in ["controlled", "natural"]:
        for rho in sorted(c["rho"].unique()):
            for h in sorted(c["h"].unique()):
                for s in seeds_c:
                    g = datasets.load_synthetic(rho, h, int(s), mode, **kw)
                    ei, y = g["edge_index"], g["y"]
                    C = int(y.max()) + 1
                    deg = structure.degrees(ei, len(y))
                    hc = synthetic.per_class_homophily(ei, y, C)
                    mino = list(g["meta"]["minority_classes"])
                    majo = [k for k in range(C) if k not in mino]
                    srows.append({"mode": mode, "rho": rho, "h": h, "seed": s,
                                  "deg_min": deg[np.isin(y, mino)].mean(), "deg_maj": deg[np.isin(y, majo)].mean(),
                                  "hom_min": hc[mino].mean(), "hom_maj": hc[majo].mean()})
    st = pd.DataFrame(srows).groupby(["mode", "rho", "h"])[["deg_min", "deg_maj", "hom_min", "hom_maj"]].mean().reset_index()
    save(st, "C4_realised_structure")


# ============================================================================ C5 regression
def _tables_with_ids(exp, dataset, loss, calibrator, models):
    """Like phase5._merged_tables, but keeps the global node id so recurring nodes can be clustered."""
    meta = phase5.load(exp).drop_duplicates("run_id").set_index("run_id")
    sel = meta[(meta["dataset"] == dataset) & (meta["loss"] == loss) & (meta["model"].isin(models))]
    per_seed = {}
    for rid, info in sel.iterrows():
        f = RES / exp / "runs" / f"{rid}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        key = f"probs__cal__{calibrator}"
        if key not in z.files:
            continue
        p, y = z[key], z["y"]
        prior = np.asarray(z["prior_r"], float)
        base = pd.DataFrame({"node": z["test_idx"], "r": -np.log(prior[y]), "h": z["h"], "h_tilde": z["h_tilde"],
                             "log_deg": np.log1p(z["deg"])})
        d = per_seed.setdefault(int(info["seed"]), base)
        d[f"correct_{info['model']}"] = (p.argmax(1) == y).astype(int)
        d[f"conf_{info['model']}"] = p.max(1)
    out = {}
    for s, d in per_seed.items():
        if all(f"conf_{m}" in d for m in models):
            d = d[np.isfinite(d["h"]) & np.isfinite(d["h_tilde"])].reset_index(drop=True)
            d["seed"] = s
            out[s] = d
    return out


def _ball_blocks(edge_index, n, k, seed=0):
    """Partition nodes into ~k contiguous graph regions by multi-source BFS (for a block bootstrap)."""
    rng = np.random.default_rng(seed)
    src, dst = edge_index
    order = np.argsort(src, kind="stable")
    src, dst = src[order], dst[order]
    start = np.searchsorted(src, np.arange(n + 1))
    block = -np.ones(n, dtype=np.int64)
    frontier = list(rng.choice(n, min(k, n), replace=False))
    for b, v in enumerate(frontier):
        block[v] = b
    while frontier:
        nxt = []
        for v in frontier:
            for u in dst[start[v]:start[v + 1]]:
                if block[u] < 0:
                    block[u] = block[v]
                    nxt.append(u)
        frontier = nxt
    iso = block < 0  # unreached nodes (other components) get their own blocks
    block[iso] = np.arange(iso.sum()) + k
    return block


def _view(d, hvar="h"):
    return pd.DataFrame({"seed": 0, "correct": d["correct_gcn"], "conf": d["conf_gcn"], "r": d["r"],
                         "h_loc": d[hvar], "log_deg": d["log_deg"]})


def _fit(d, stats=None, hvar="h"):
    return attribution.fit_calibration_regression(_view(d, hvar), stats)


def stage_regression(a):
    cfg = config.load_config()
    rows = []
    for ds in REAL_A:
        tabs = _tables_with_ids("E3real", ds, "ce", "ts", ["gcn", "mlp"])
        if not tabs:
            print(f"  skip {ds}"); continue
        full = pd.concat(tabs.values(), ignore_index=True)
        stats = attribution._design(_view(full))[1]  # fixed standardisation, as in phase5
        point = _fit(full, stats)
        g = datasets.load_real(ds, cfg.get("data_root", "data"))
        blocks = _ball_blocks(g["edge_index"], len(g["y"]), a.blocks)
        full["block"] = blocks[full["node"].to_numpy()]
        rng = np.random.default_rng(0)
        seeds = np.array(sorted(tabs))
        schemes = {"seed_then_node": [], "seed_only": [], "graph_block": []}
        by_block = {b: idx for b, idx in full.groupby("block").groups.items()}
        bkeys = np.array(list(by_block))
        for _ in range(a.B):
            parts = [tabs[s].iloc[rng.integers(0, len(tabs[s]), len(tabs[s]))] for s in rng.choice(seeds, len(seeds))]
            r = _fit(pd.concat(parts, ignore_index=True), stats);  r and schemes["seed_then_node"].append(r)
            r = _fit(pd.concat([tabs[s] for s in rng.choice(seeds, len(seeds))], ignore_index=True), stats);  r and schemes["seed_only"].append(r)
            pick = rng.choice(bkeys, len(bkeys))
            r = _fit(full.loc[np.concatenate([by_block[b] for b in pick])], stats);  r and schemes["graph_block"].append(r)
        for sch, bl in schemes.items():
            bt = pd.DataFrame(bl)
            for coef in ["alpha", "beta", "gamma_r", "gamma_h", "gamma_rh", "gamma_d"]:
                lo, hi = np.percentile(bt[coef], [2.5, 97.5])
                rows.append({"dataset": NAMES[ds], "scheme": sch, "coef": coef, "estimate": point[coef],
                             "ci_low": lo, "ci_high": hi, "excludes_zero": bool(lo > 0 or hi < 0),
                             "n_rows": len(full), "n_unique_nodes": full["node"].nunique()})
        print(f"  {ds}: done", flush=True)
    save(pd.DataFrame(rows), "C5_regression_schemes")


# ============================================================================ C6 true-class probability
def stage_trueprob(a):
    meta = phase5.load("E1a").drop_duplicates("run_id")
    meta = meta[(meta["model"] == "gcn") & (meta["loss"] == "ce")]
    rows = []
    for _, info in meta.iterrows():
        f = RES / "E1a" / "runs" / f"{info['run_id']}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        if "probs__cal__ts" not in z.files:
            continue
        p, y, mino = z["probs__cal__ts"], z["y"], list(z["minority"])
        m = np.isin(y, mino)
        if not m.any():
            continue
        pm, ym = p[m], y[m]
        pred = pm.argmax(1)
        rows.append({"rho": info["rho"], "h": info["h"], "seed": info["seed"],
                     "top_conf": pm.max(1).mean(), "accuracy": (pred == ym).mean(),
                     "gap_top_label": (pm.max(1) - (pred == ym)).mean(),
                     "p_true_class": pm[np.arange(len(ym)), ym].mean(),
                     "share_pred_majority": (~np.isin(pred, mino)).mean(),
                     "minority_predicted_any": bool(np.isin(p.argmax(1), mino).any())})
    t = pd.DataFrame(rows)
    g = t.groupby(["rho", "h"]).mean(numeric_only=True).reset_index().drop(columns=["seed"])
    save(g, "C6_true_class_probability")


# ============================================================================ C7 matched baselines
def stage_matched(a):
    meta = phase5.load("E3real").drop_duplicates("run_id")
    meta = meta[meta["model"] == "gcn"]
    rows = []
    for _, info in meta.iterrows():
        f = RES / "E3real" / "runs" / f"{info['run_id']}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        y, prior, mino = z["y"], np.asarray(z["prior_r"], float), list(z["minority"])
        C = len(prior)
        for cal in ["ts", "dirichlet"]:
            key = f"probs__cal__{cal}"
            if key not in z.files:
                continue
            p = z[key].astype(float)
            base = {"dataset": NAMES[info["dataset"]], "loss": info["loss"], "calibrator": cal, "seed": info["seed"],
                    "min_rel_cwece": metrics.classwise_ece_relative(p, y, 15, mino), "nll": metrics.nll(p, y),
                    "brier": metrics.brier(p, y)}
            for rule in ["argmax", "balanced"]:
                pred = p.argmax(1) if rule == "argmax" else (p / np.clip(prior, 1e-12, None)).argmax(1)
                rows.append({**base, "rule": rule,
                             "min_recall": float(np.mean(recall_score(y, pred, labels=mino, average=None, zero_division=0))),
                             "macro_f1": float(f1_score(y, pred, labels=list(range(C)), average="macro", zero_division=0))})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "C7_matched_runs.csv", index=False)
    out = []
    for keys, gdf in t.groupby(["dataset", "loss", "calibrator", "rule"]):
        row = dict(zip(["dataset", "loss", "calibrator", "rule"], keys))
        for m in ["min_rel_cwece", "min_recall", "macro_f1", "nll", "brier"]:
            mu, lo, hi = ci(gdf[m], B=2000)
            row[m] = mu; row[m + "_lo"] = lo; row[m + "_hi"] = hi
        row["n"] = len(gdf)
        out.append(row)
    save(pd.DataFrame(out), "C7_matched_grid")


# ============================================================================ C9 calibration-set sizes
def stage_calsets(a):
    cfg = config.load_config()
    meta = phase5.load("E4").drop_duplicates("run_id")
    rows = []
    labels = {}
    for _, info in meta.iterrows():
        f = RES / "E4" / "runs" / f"{info['run_id']}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        if "split__cal_match" not in z.files:
            continue
        ds = info["dataset"]
        if ds not in labels:
            labels[ds] = datasets.load_real(ds, cfg.get("data_root", "data"))["y"]
        y = labels[ds]
        C = int(y.max()) + 1
        mino = list(z["minority"])
        for cs in ["cal_match", "cal_mismatch"]:
            idx = z[f"split__{cs}"]
            cnt = np.bincount(y[idx], minlength=C)
            rows.append({"dataset": NAMES[ds], "rho": info["rho"], "seed": info["seed"], "set": cs, "total": len(idx),
                         "minority_per_class": cnt[mino].mean(),
                         "majority_per_class": np.delete(cnt, mino).mean(),
                         "min_count_any_class": cnt.min()})
    t = pd.DataFrame(rows).drop_duplicates(["dataset", "rho", "seed", "set"])
    g = t.groupby(["dataset", "rho", "set"])[["total", "minority_per_class", "majority_per_class", "min_count_any_class"]].mean().reset_index()
    save(g, "C9_calibration_set_sizes", floatfmt="%.1f")


# ============================================================================ C6 (real graphs)
def stage_trueprob_real(a):
    """Minority test nodes of E3-real (regime A): top-label gap vs probability on the true class."""
    meta = phase5.load("E3real").drop_duplicates("run_id")
    meta = meta[(meta["model"] == "gcn") & (meta["loss"].isin(["ce", "wce", "bs"]))]
    rows = []
    for _, info in meta.iterrows():
        f = RES / "E3real" / "runs" / f"{info['run_id']}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        y, mino = z["y"], list(z["minority"])
        m = np.isin(y, mino)
        if not m.any():
            continue
        for cal in ["ts", "dirichlet"]:
            key = f"probs__cal__{cal}"
            if key not in z.files:
                continue
            p = z[key].astype(float)
            pm, ym = p[m], y[m]
            pred = pm.argmax(1)
            rows.append({"dataset": NAMES[info["dataset"]], "loss": info["loss"], "calibrator": cal, "seed": info["seed"],
                         "n_minority_nodes": int(m.sum()), "top_conf": pm.max(1).mean(), "accuracy": (pred == ym).mean(),
                         "gap_top_label": (pm.max(1) - (pred == ym)).mean(),
                         "p_true_class": pm[np.arange(len(ym)), ym].mean(),
                         "true_class_prevalence": m.mean() / len(mino),
                         "share_pred_majority": (~np.isin(pred, mino)).mean(),
                         "minority_predicted_any": bool(np.isin(p.argmax(1), mino).any())})
    t = pd.DataFrame(rows)
    t.to_csv(OUT / "C6_true_class_probability_real_runs.csv", index=False)
    g = t.groupby(["dataset", "loss", "calibrator"]).mean(numeric_only=True).reset_index().drop(columns=["seed"])
    save(g, "C6_true_class_probability_real")


STAGES = {"raw": stage_raw, "tests": stage_tests, "mediation": stage_mediation, "regression": stage_regression,
          "trueprob": stage_trueprob, "matched": stage_matched, "calsets": stage_calsets,
          "trueprob_real": stage_trueprob_real}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["all"] + list(STAGES))
    ap.add_argument("--B", type=int, default=1000)
    ap.add_argument("--blocks", type=int, default=200)
    ap.add_argument("--struct_seeds", type=int, default=3)
    a = ap.parse_args()
    todo = list(STAGES) if a.stage == "all" else [a.stage]
    if a.stage == "all" and a.B == 1000:
        a.B = 300  # keeps `all` to roughly an hour on a laptop; rerun `regression --B 1000` for the final table
    for s in todo:
        print(f"\n##### stage {s} #####", flush=True)
        try:
            STAGES[s](a)
        except (Exception, SystemExit):
            traceback.print_exc()
            print(f"  stage {s} FAILED; continuing")
    print(f"\nOutputs in {OUT}")


if __name__ == "__main__":
    main()
