"""Diagnose the Amazon-Computers GCN+CE baseline (E3real), which reaches Macro-F1 ~0.30.

Question: is the network underfitting because of the feature preprocessing
(row-normalised bag-of-words) under the fixed training recipe?
Holds everything else fixed (regime-A split, 2-layer GCN, CE, Adam, early stopping on
validation Macro-F1) and varies only feature normalisation and weight decay.

Usage:  python scripts/diag_computers.py            (8 runs, ~5-10 min on CPU)
        python scripts/diag_computers.py --model sage
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sklearn.metrics import balanced_accuracy_score, f1_score, recall_score  # noqa: E402

from calib_gnn import datasets  # noqa: E402
from calib_gnn.config import load_config  # noqa: E402
from calib_gnn.splits import regime_a_split  # noqa: E402
from calib_gnn.train import train_torch  # noqa: E402


def raw_computers(root: str):
    """Same nodes/edges/labels as datasets.load_real('computers'), but unnormalised features."""
    from torch_geometric.datasets import Amazon
    d = Amazon(root, "Computers")[0]
    x, y = d.x.numpy().astype(np.float32), d.y.numpy()
    ei = datasets.clean_edges(d.edge_index.numpy(), d.num_nodes)
    keep = datasets.largest_cc(ei, d.num_nodes)
    x, y, ei = datasets._subgraph(x, y, ei, keep)
    g = datasets._pack(x, ei, y, "none", name="computers")
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gcn")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    ap.add_argument("--data-root", default=str(ROOT / "data"))
    args = ap.parse_args()

    cfg = load_config()
    base = dict(cfg["training"])
    g = raw_computers(args.data_root)
    x_raw, y, ei, C = g["x"], g["y"], g["edge_index"], g["num_classes"]
    counts = np.bincount(y, minlength=C)
    small = np.argsort(counts)[:2]
    print(f"computers: N={len(y)} F={x_raw.shape[1]} C={C} class sizes={counts.tolist()}")
    print(f"nonzeros per node: mean={np.mean((x_raw > 0).sum(1)):.1f}  "
          f"row-normalised feature mean (nonzero entries)={np.mean(1 / np.maximum((x_raw > 0).sum(1), 1)):.4f}")
    print(f"two smallest classes (reported as 'small recall'): {small.tolist()}\n")

    variants = [("row", 5e-4), ("none", 5e-4), ("zscore_train", 5e-4), ("row", 0.0)]
    hdr = f"{'norm':13s} {'wd':>7s} seed  train_acc  macro_f1  bal_acc  small_rec  best_ep  epochs  logit_sd   time"
    print(hdr)
    print("-" * len(hdr))
    for norm, wd in variants:
        for seed in args.seeds:
            split = regime_a_split(y, seed)
            if norm == "row":
                x = datasets.row_normalize(x_raw)
            elif norm == "zscore_train":
                x = datasets.zscore_with_train(x_raw, split["train"])
            else:
                x = x_raw
            tcfg = dict(base, weight_decay=wd)
            t0 = time.time()
            logits, info = train_torch(x, ei, y, split, args.model, "ce", seed, tcfg, C)
            pred = logits.argmax(1)
            tr, te = split["train"], split["test"]
            tr_acc = float((pred[tr] == y[tr]).mean())
            f1 = f1_score(y[te], pred[te], average="macro", labels=list(range(C)), zero_division=0)
            ba = balanced_accuracy_score(y[te], pred[te])
            rec = recall_score(y[te], pred[te], labels=list(small), average="macro", zero_division=0)
            print(f"{norm:13s} {wd:7.0e} {seed:4d}  {tr_acc:9.3f}  {f1:8.3f}  {ba:7.3f}  {rec:9.3f}  "
                  f"{info['best_epoch']:7d}  {info['epochs_run']:6d}  {logits.std():8.2f}  {time.time() - t0:5.0f}s",
                  flush=True)
    print("\nRead: if 'none' or 'zscore_train' reaches macro_f1 >~ 0.75 with train_acc near 1 while 'row' "
          "stays low, the E3real Computers rows are a preprocessing artifact and must be rerun.")


if __name__ == "__main__":
    main()
