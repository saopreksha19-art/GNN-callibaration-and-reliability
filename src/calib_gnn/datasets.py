"""Dataset loading and preprocessing (Phase 3, "Datasets" / "Preprocessing").

Every loader returns a plain dict of NumPy arrays:
  x (N, F) float32, edge_index (2, 2E) int64 undirected without self-loops, y (N,) int64,
  num_classes, feature_norm ('row' | 'zscore_train' | 'none'),
  official_splits: list of (train_mask, val_mask, test_mask) or None.
Synthetic graphs come from synthetic.py and need no torch.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from . import synthetic

FILTERED_URLS = {
    # Platonov et al. (2023) filtered versions without duplicate nodes.
    "chameleon_filtered": "https://github.com/yandex-research/heterophilous-graphs/raw/main/data/chameleon_filtered.npz",
    "squirrel_filtered": "https://github.com/yandex-research/heterophilous-graphs/raw/main/data/squirrel_filtered.npz",
}
HETERO_NAMES = {"roman_empire": "Roman-empire", "amazon_ratings": "Amazon-ratings", "tolokers": "Tolokers"}


def clean_edges(edge_index: np.ndarray, num_nodes: int) -> np.ndarray:
    """Undirected, deduplicated, no self-loops; both directions stored."""
    ei = np.asarray(edge_index, dtype=np.int64)
    ei = ei[:, ei[0] != ei[1]]
    a, b = np.minimum(ei[0], ei[1]), np.maximum(ei[0], ei[1])
    key = np.unique(a * num_nodes + b)
    a, b = key // num_nodes, key % num_nodes
    return np.stack([np.concatenate([a, b]), np.concatenate([b, a])]).astype(np.int64)


def row_normalize(x: np.ndarray) -> np.ndarray:
    s = x.sum(1, keepdims=True)
    s[s == 0] = 1.0
    return (x / s).astype(np.float32)


def zscore_with_train(x: np.ndarray, train_idx: np.ndarray) -> np.ndarray:
    """Feature standardisation using TRAINING-node statistics only (leakage control 4)."""
    mu = x[train_idx].mean(0)
    sd = x[train_idx].std(0)
    sd[sd == 0] = 1.0
    return ((x - mu) / sd).astype(np.float32)


def largest_cc(edge_index: np.ndarray, num_nodes: int) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    A = coo_matrix((np.ones(edge_index.shape[1]), (edge_index[0], edge_index[1])), shape=(num_nodes, num_nodes))
    _, lab = connected_components(A, directed=False)
    return np.flatnonzero(lab == np.bincount(lab).argmax())


def _subgraph(x, y, edge_index, keep):
    remap = -np.ones(len(y), dtype=np.int64)
    remap[keep] = np.arange(len(keep))
    m = (remap[edge_index[0]] >= 0) & (remap[edge_index[1]] >= 0)
    return x[keep], y[keep], remap[edge_index[:, m]]


def _pack(x, edge_index, y, norm, official=None, name=""):
    y = np.asarray(y, dtype=np.int64)
    _, y = np.unique(y, return_inverse=True)            # remap labels to 0..C-1
    ei = clean_edges(edge_index, len(y))
    if norm == "row":
        x = row_normalize(np.asarray(x, dtype=np.float32))
    return {"name": name, "x": np.asarray(x, dtype=np.float32), "edge_index": ei, "y": y,
            "num_classes": int(y.max()) + 1, "feature_norm": norm, "official_splits": official}


def load_real(name: str, root: str | Path = "data") -> dict:
    root = str(root)
    name = name.lower()
    if name in ("cora", "citeseer", "pubmed"):
        from torch_geometric.datasets import Planetoid
        d = Planetoid(root, {"cora": "Cora", "citeseer": "CiteSeer", "pubmed": "PubMed"}[name])[0]
        return _pack(d.x.numpy(), d.edge_index.numpy(), d.y.numpy(), "row", name=name)
    if name == "computers":
        from torch_geometric.datasets import Amazon
        d = Amazon(root, "Computers")[0]
        x, y, ei = d.x.numpy(), d.y.numpy(), clean_edges(d.edge_index.numpy(), d.num_nodes)
        keep = largest_cc(ei, d.num_nodes)
        x, y, ei = _subgraph(x, y, ei, keep)
        # Deviation (1 Dec, Phase 4): z-score with training-node statistics instead of row
        # normalisation. Row-normalised features (~270 nonzeros/node, values ~0.0075) left GCN+CE
        # underfitting under the fixed recipe (train acc 0.68, Macro-F1 0.30); z-score gives
        # 0.91-0.93 (scripts/diag_computers.py). Same treatment as the heterophilous benchmarks.
        return _pack(x, ei, y, "zscore_train", name=name)
    if name in HETERO_NAMES:
        from torch_geometric.datasets import HeterophilousGraphDataset
        d = HeterophilousGraphDataset(root, HETERO_NAMES[name])[0]
        tm, vm, sm = d.train_mask.numpy(), d.val_mask.numpy(), d.test_mask.numpy()
        official = [(tm[:, k], vm[:, k], sm[:, k]) for k in range(tm.shape[1])]
        return _pack(d.x.numpy(), d.edge_index.numpy(), d.y.numpy(), "zscore_train", official, name)
    if name in FILTERED_URLS:
        from torch_geometric.data import download_url
        folder = Path(root) / name
        path = folder / Path(FILTERED_URLS[name]).name
        if not path.exists():
            download_url(FILTERED_URLS[name], str(folder))
        z = np.load(path)
        needed = {"node_features", "node_labels", "edges"}
        if not needed.issubset(z.files):
            raise KeyError(f"{path} has keys {z.files}; expected {needed}. Report this output.")
        ei = z["edges"].T if z["edges"].shape[1] == 2 else z["edges"]
        return _pack(z["node_features"], ei, z["node_labels"], "row", name=name)
    raise ValueError(f"unknown dataset {name}")


def load_synthetic(rho, h, seed, mode="controlled", **gen_kw) -> dict:
    g = synthetic.generate_csbm(rho=rho, h=h, seed=seed, mode=mode, **gen_kw)
    out = {"name": f"csbm_{mode}", "x": g["x"], "edge_index": g["edge_index"], "y": g["y"],
           "num_classes": g["meta"]["C"], "feature_norm": "none", "official_splits": None,
           "meta": g["meta"]}
    return out
