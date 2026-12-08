"""Graph-aware post-hoc calibrator fitted AFTER the fact from stored logits (pilot check 8).

CaGCN-style (Wang et al., NeurIPS 2021): a 2-layer GCN reads every node's frozen logits and
outputs a positive per-node scale t_i; calibrated logits are z_i * t_i, so predictions never
change. Fitted by NLL on the calibration split only (inner 80/20 split for early stopping).
GATS (Hsu et al., 2022) was planned, but its official code needs torch-scatter, which is not
installed on Apple Silicon here; CaGCN is the standard graph-aware alternative and needs only PyG.

Writes runs/<run_id>.cagcn.csv (same columns as other metric rows, calibrator='cagcn') and
runs/<run_id>.cagcn.npz (test probabilities). Resumable: finished runs are skipped.
Usage:  python scripts/fit_graph_calibrator.py --exp E3real --models gcn
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calib_gnn import datasets, metrics  # noqa: E402
from calib_gnn.config import load_config  # noqa: E402


def run_cagcn(logits, y, edge_index, cal_idx, seed, epochs=1000, patience=50):
    """Fit the per-node scale network on calibration nodes; return softmax(z * t) for ALL nodes."""
    import copy

    import torch
    import torch.nn.functional as F
    from torch_geometric.nn import GCNConv

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    Z = torch.as_tensor(logits, dtype=torch.float32)
    EI = torch.as_tensor(edge_index, dtype=torch.long)
    Y = torch.as_tensor(y, dtype=torch.long)
    C = Z.shape[1]

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.c1, self.c2 = GCNConv(C, 16, cached=True), GCNConv(16, 1, cached=True)

        def forward(self, z, ei):
            h = F.dropout(F.relu(self.c1(z, ei)), 0.5, self.training)
            return F.softplus(self.c2(h, ei)) + 1e-3          # positive per-node scale

    perm = rng.permutation(np.asarray(cal_idx))
    n_fit = max(1, int(0.8 * len(perm)))
    fit_i = torch.as_tensor(perm[:n_fit])
    stop_i = torch.as_tensor(perm[n_fit:] if len(perm) > n_fit else perm[:1])
    net = Net()
    opt = torch.optim.Adam(net.parameters(), lr=0.01, weight_decay=5e-3)
    best, best_state, bad = np.inf, copy.deepcopy(net.state_dict()), 0
    for _ in range(epochs):
        net.train()
        opt.zero_grad()
        F.cross_entropy((Z * net(Z, EI))[fit_i], Y[fit_i]).backward()
        opt.step()
        net.eval()
        with torch.no_grad():
            v = float(F.cross_entropy((Z * net(Z, EI))[stop_i], Y[stop_i]))
        if v < best - 1e-6:
            best, best_state, bad = v, copy.deepcopy(net.state_dict()), 0
        else:
            bad += 1
            if bad >= patience:
                break
    net.load_state_dict(best_state)
    net.eval()
    with torch.no_grad():
        return torch.softmax(Z * net(Z, EI), dim=1).numpy().astype(np.float64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--models", nargs="*", default=["gcn"])
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    cfg = load_config()
    out = ROOT / cfg["results_root"] / a.exp
    runs = out / "runs"
    meta = pd.concat([pd.read_csv(f) for f in sorted(runs.glob("*.csv")) if ".cagcn" not in f.name],
                     ignore_index=True).drop_duplicates("run_id").set_index("run_id")
    todo = [rid for rid in meta.index if meta.loc[rid, "model"] in a.models
            and not (runs / f"{rid}.cagcn.csv").exists()]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{a.exp}: {len(todo)} runs to calibrate with CaGCN")
    n_null = cfg["evaluation"]["null_resamples"]
    graphs = {}
    try:
        from tqdm import tqdm
        it = tqdm(todo)
    except ImportError:
        it = todo
    for rid in it:
        z = np.load(runs / f"{rid}.npz")
        if "logits_all" not in z.files:
            print(f"skip {rid}: no stored logits (run predates update 2)")
            continue
        info = meta.loc[rid]
        if info["dataset"] == "csbm":
            kw = {k: v for k, v in cfg["synthetic"].items()}
            g = datasets.load_synthetic(info["rho"], info["h"], int(info["seed"]), info["mode"], **kw)
        else:
            if info["dataset"] not in graphs:
                graphs[info["dataset"]] = datasets.load_real(info["dataset"], ROOT / cfg["data_root"])
            g = graphs[info["dataset"]]
        y, ei, logits = g["y"], g["edge_index"], z["logits_all"].astype(np.float64)
        test = z["split__test"]
        mino = list(z["minority"])
        base = pd.read_csv(runs / f"{rid}.csv").iloc[0].to_dict()
        rows, store = [], {}
        for cs in [k[len("split__"):] for k in z.files if k.startswith("split__cal")]:
            t0 = time.time()
            p_all = run_cagcn(logits, y, ei, z[f"split__{cs}"], int(info["seed"]))
            pt = p_all[test]
            row = {**base, "cal_set": cs, "calibrator": "cagcn", "cal_time_s": time.time() - t0}
            for k in [c for c in row if c.startswith(("ece", "ada_ece", "cw_ece", "nll", "brier", "gap_", "mean_conf",
                                                       "accuracy", "macro_f1", "balanced_accuracy", "minority_",
                                                       "auroc", "auprc", "cal_T", "cal_lam", "prev_min"))]:
                row.pop(k, None)
            row.update(metrics.calibration_metrics(pt, y[test], mino))
            row.update(metrics.classification_metrics(pt, y[test], mino))
            if n_null:
                null = metrics.perfect_calibration_null(
                    pt, lambda p, yy: metrics.classwise_ece(p, yy, classes=mino), n_null, seed=int(info["seed"]))
                row["cw_ece_min_null_p95"] = float(np.percentile(null, 95))
            rows.append(row)
            store[f"probs__{cs}__cagcn"] = pt.astype(np.float32)
        np.savez_compressed(runs / f"{rid}.cagcn.npz", **store)
        pd.DataFrame(rows).to_csv(runs / f"{rid}.cagcn.csv", index=False)
    print("done")


if __name__ == "__main__":
    main()
