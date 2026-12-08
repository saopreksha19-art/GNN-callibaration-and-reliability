"""Phase 4 pilot (Phase 3 "Risks and pilot checks"). Uses pilot seeds only (never reused).

Automated here: checks 1-7.  Check 8 (GATS) comes with the GATS wrapper; check 9 (selection
sensitivity) runs after the first E1a batch; check 10 (TAM/GraphENS convention) is manual.

Writes results/pilot/pilot_report.json and configs/frozen.yaml (with the chosen s).
Usage:
  python scripts/pilot.py                 # all automated checks (downloads real datasets)
  python scripts/pilot.py --no-real       # synthetic checks only (fast, ~10-20 min)
  python scripts/pilot.py --fake          # pipeline test without torch (numbers meaningless)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calib_gnn import datasets, metrics, splits  # noqa: E402
from calib_gnn.calibrators import softmax  # noqa: E402
from calib_gnn.config import expand, load_config  # noqa: E402


def bacc(logits, y, idx):
    from sklearn.metrics import balanced_accuracy_score
    return float(balanced_accuracy_score(y[idx], logits[idx].argmax(1)))


def synth(cfg, rho, h, seed, s, mode="controlled"):
    kw = {k: v for k, v in cfg["synthetic"].items() if k != "s"}
    return datasets.load_synthetic(rho, h, seed, mode, s=s, **kw)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fake", action="store_true")
    ap.add_argument("--no-real", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    pc, tcfg = cfg["pilot"], cfg["training"]
    from calib_gnn.train import train_fake, train_torch
    train = train_fake if a.fake else train_torch
    seeds = pc["seeds"]
    report, t_start = {"started": dt.datetime.now().isoformat(timespec="seconds"), "fake": a.fake}, time.time()

    def fit(g, sp, model, loss="ce", seed=seeds[0], tc=tcfg):
        return train(g["x"], g["edge_index"], g["y"], sp, model, loss, seed, tc, g["num_classes"])

    # ---- Check 2: feature separation s (validation only)
    print("Check 2: choosing s so that MLP balanced accuracy is in", pc["target_mlp_bacc"])
    lo, hi = pc["target_mlp_bacc"]
    target = (lo + hi) / 2
    s_scores = {}
    for s in pc["s_grid"]:
        vals = []
        for sd in seeds:
            g = synth(cfg, 1, 0.5, sd, s)
            sp = splits.regime_a_split(g["y"], sd)
            logits, _ = fit(g, sp, "mlp", seed=sd)
            vals.append(bacc(logits, g["y"], sp["val"]))
        s_scores[s] = float(np.mean(vals))
        print(f"   s={s:<5} MLP val bAcc={s_scores[s]:.3f}")
    s_best = min(s_scores, key=lambda s: abs(s_scores[s] - target))
    report["check2_s"] = {"scores": s_scores, "chosen": s_best,
                          "pass": lo <= s_scores[s_best] <= hi}

    # ---- Check 3: achieved per-class homophily in every cell
    print("Check 3: achieved homophily in all 20 cells")
    worst, worst_ratio, redraws, isolated = 0.0, 0.0, 0, 0
    for rho in [1, 3, 10, 30]:
        for h in [0.1, 0.3, 0.5, 0.7, 0.9]:
            m = synth(cfg, rho, h, seeds[0], s_best)["meta"]
            dev = np.abs(np.array(m["h_achieved_per_class"]) - h)
            worst = max(worst, float(dev.max()))
            worst_ratio = max(worst_ratio, float(np.max(dev / np.array(m["h_tolerance_per_class"]))))
            redraws += m["redraws"]
            isolated = max(isolated, m["isolated_nodes"])
    report["check3_homophily"] = {"max_abs_deviation": worst, "max_deviation_over_tolerance": worst_ratio,
                                  "total_redraws": redraws, "max_isolated_nodes": isolated,
                                  "pass": worst_ratio <= 1.0}
    print(f"   max deviation {worst:.4f} ({worst_ratio:.2f} x tolerance), redraws {redraws}, "
          f"max isolated nodes {isolated}")

    # ---- Check 4: the graph matters
    print("Check 4: GCN vs MLP across the h grid (rho=1); GCN must stay below the ceiling")
    gaps, gcn_acc = {}, {}
    for h in (0.1, 0.3, 0.5, 0.7, 0.9):
        g = synth(cfg, 1, h, seeds[0], s_best)
        sp = splits.regime_a_split(g["y"], seeds[0])
        b = {m: bacc(fit(g, sp, m)[0], g["y"], sp["val"]) for m in ("mlp", "gcn")}
        gaps[h], gcn_acc[h] = b["gcn"] - b["mlp"], b["gcn"]
        print(f"   h={h}: MLP {b['mlp']:.3f}  GCN {b['gcn']:.3f}  gap {gaps[h]:+.3f}")
    report["check4_graph_matters"] = {"gcn_minus_mlp": gaps, "gcn_val_bacc": gcn_acc,
                                      "pass": gaps[0.9] > 0 and gaps[0.1] < gaps[0.9] and max(gcn_acc.values()) <= 0.97}

    # ---- Checks 5-7 at rho = 30
    print("Checks 5-7 at rho=30, h=0.5 (GCN, CE, uncalibrated)")
    g = synth(cfg, 30, 0.5, seeds[0], s_best)
    sp = splits.regime_a_split(g["y"], seeds[0])
    mino = g["meta"]["minority_classes"]
    test_counts = np.bincount(g["y"][sp["test"]], minlength=5)[mino].tolist()
    report["check5_minority_test_counts"] = {"counts": test_counts, "pass": min(test_counts) >= 20}
    logits, _ = fit(g, sp, "gcn")
    p = softmax(logits[sp["test"]])
    yt = g["y"][sp["test"]]
    null = metrics.perfect_calibration_null(p, lambda pp, yy: metrics.classwise_ece(pp, yy, classes=mino), 1000, seeds[0])
    p95 = float(np.percentile(null, 95))
    obs = metrics.classwise_ece(p, yt, classes=mino)
    report["check6_null_band"] = {"minority_cwECE_observed": obs, "null_p95": p95, "pass": p95 <= 0.10}
    npred = int(np.isin(p.argmax(1), mino).sum())
    report["check7_minority_predictions"] = {"count": npred, "pass": npred >= 5}
    print(f"   minority test counts {test_counts}; null p95 {p95:.4f} (observed {obs:.4f}); minority predictions {npred}")

    # ---- Check 1: timing and budget
    print("Check 1: time per epoch for every dataset x model")
    tt = dict(tcfg, max_epochs=pc["timing_epochs"], patience=10**9)
    per_epoch = {}
    real_sets = set()
    for e in ("E3real", "E4"):
        real_sets |= set(cfg["experiments"][e]["datasets"])
    graphs = {"csbm": synth(cfg, 10, 0.5, seeds[0], s_best)}
    if not a.no_real:
        for ds in sorted(real_sets):
            try:
                graphs[ds] = datasets.load_real(ds, ROOT / cfg["data_root"])
            except Exception as e:  # noqa: BLE001
                print(f"   could not load {ds}: {type(e).__name__}: {e}")
                report.setdefault("load_errors", {})[ds] = f"{type(e).__name__}: {e}"
    for ds, gg in graphs.items():
        if gg["feature_norm"] == "zscore_train":
            gg = dict(gg)
            gg["x"] = datasets.zscore_with_train(gg["x"], np.arange(len(gg["y"])))
        sp = splits.regime_a_split(gg["y"], seeds[0])
        for m in ("mlp", "gcn", "sage", "gat"):
            try:
                _, info = fit(gg, sp, m, tc=tt)
                per_epoch[f"{ds}|{m}"] = info["time_per_epoch_s"]
                print(f"   {ds:20s} {m:5s} {info['time_per_epoch_s'] * 1000:8.1f} ms/epoch")
            except Exception as e:  # noqa: BLE001
                per_epoch[f"{ds}|{m}"] = None
                print(f"   {ds:20s} {m:5s} FAILED: {type(e).__name__}: {e}")
    E = pc["assumed_epochs_per_run"]
    cfg_s = dict(cfg)
    cfg_s["synthetic"] = dict(cfg["synthetic"], s=s_best)
    budget, missing = {}, set()
    for exp in cfg["experiments"]:
        hours = 0.0
        for spec in expand(cfg_s, exp):
            t = per_epoch.get(f"{spec.dataset}|{spec.model}")
            if t is None:
                missing.add(f"{spec.dataset}|{spec.model}")
                continue
            hours += t * E / 3600
        budget[exp] = round(hours, 2)
    total = round(sum(budget.values()), 2)
    report["check1_budget"] = {"ms_per_epoch": {k: (None if v is None else round(v * 1000, 2)) for k, v in per_epoch.items()},
                               "assumed_epochs_per_run": E, "hours_by_experiment": budget,
                               "total_hours": total, "not_timed": sorted(missing), "pass": total <= 30 and not missing}
    print(f"   estimated hours by experiment: {budget}  total {total}")

    # ---- write outputs
    report["minutes"] = round((time.time() - t_start) / 60, 1)
    report["all_automated_checks_pass"] = all(v["pass"] for k, v in report.items() if k.startswith("check"))
    out = ROOT / "results" / ("pilot_FAKE" if a.fake else "pilot")
    out.mkdir(parents=True, exist_ok=True)
    (out / "pilot_report.json").write_text(json.dumps(report, indent=2))
    if not a.fake:
        (ROOT / "configs" / "frozen.yaml").write_text(yaml.safe_dump({
            "synthetic_s": float(s_best), "frozen_on": dt.date.today().isoformat(),
            "pilot_all_automated_checks_pass": report["all_automated_checks_pass"]}))
    print("\nSUMMARY")
    for k, v in report.items():
        if k.startswith("check"):
            print(f"  {'PASS' if v['pass'] else 'FAIL'}  {k}")
    print(f"Report: {out / 'pilot_report.json'}   (paste it into the chat)")


if __name__ == "__main__":
    main()
