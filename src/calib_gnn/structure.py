"""Structural statistics (Phase 2 definitions). Pure NumPy.

Edge index convention: undirected graph stored with both directions, shape (2, 2E),
no self-loops. All homophily quantities use TRUE labels and are diagnostic only:
they must never be fed into a model or calibrator.
"""
from __future__ import annotations

import numpy as np


def degrees(edge_index: np.ndarray, num_nodes: int) -> np.ndarray:
    return np.bincount(edge_index[0], minlength=num_nodes).astype(np.int64)


def local_homophily(edge_index: np.ndarray, y: np.ndarray) -> np.ndarray:
    """h_i = share of i's neighbours with i's label. NaN for isolated nodes."""
    n = len(y)
    src, dst = edge_index
    same = (y[src] == y[dst]).astype(float)
    num = np.bincount(src, weights=same, minlength=n)
    deg = np.bincount(src, minlength=n).astype(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        h = num / deg
    h[deg == 0] = np.nan
    return h


def degree_weighted_class_share(edge_index: np.ndarray, y: np.ndarray, C: int) -> np.ndarray:
    """pi_bar_c = (sum of degrees of class-c nodes) / (2|E|)."""
    deg = degrees(edge_index, len(y))
    tot = deg.sum()
    return np.array([deg[y == c].sum() / tot for c in range(C)])


def adjusted_local_homophily(edge_index: np.ndarray, y: np.ndarray, C: int) -> np.ndarray:
    """h_tilde_i = (h_i - pi_bar_{y_i}) / (1 - pi_bar_{y_i}). 0 = chance level."""
    h = local_homophily(edge_index, y)
    pib = degree_weighted_class_share(edge_index, y, C)
    base = pib[y]
    return (h - base) / (1.0 - base)


def edge_homophily(edge_index: np.ndarray, y: np.ndarray) -> float:
    src, dst = edge_index
    return float(np.mean(y[src] == y[dst]))


def adjusted_homophily(edge_index: np.ndarray, y: np.ndarray, C: int) -> float:
    """Graph-level adjusted homophily (Platonov et al., 2023)."""
    h_edge = edge_homophily(edge_index, y)
    pib = degree_weighted_class_share(edge_index, y, C)
    s = np.sum(pib ** 2)
    return float((h_edge - s) / (1.0 - s))


def imbalance_ratio(y: np.ndarray, C: int) -> float:
    counts = np.bincount(y, minlength=C)
    counts = counts[counts > 0]
    return float(counts.max() / counts.min())


def graph_summary(edge_index: np.ndarray, y: np.ndarray, C: int) -> dict:
    deg = degrees(edge_index, len(y))
    counts = np.bincount(y, minlength=C)
    return {
        "num_nodes": int(len(y)),
        "num_edges_undirected": int(edge_index.shape[1] // 2),
        "num_classes": int(C),
        "mean_degree": float(deg.mean()),
        "median_degree": float(np.median(deg)),
        "share_degree_le2": float(np.mean(deg <= 2)),
        "isolated_nodes": int(np.sum(deg == 0)),
        "edge_homophily": edge_homophily(edge_index, y),
        "adjusted_homophily": adjusted_homophily(edge_index, y, C),
        "class_counts": counts.tolist(),
        "imbalance_ratio": imbalance_ratio(y, C),
    }
