"""Imbalanced contextual SBM with per-class homophily control (Phase 3, Algorithm 1).

Two edge modes:
  - "controlled": every class has the same expected degree d_bar and the same
    expected same-class neighbour share h. Rarity and structure are independent.
  - "natural":    classic SBM with one p_in and one p_out for all classes, chosen
    to hit overall edge homophily h and mean degree d_bar. Minority nodes then
    get fewer same-class neighbours purely because their class is small
    (reproduces the real-world confound; used to validate h_tilde).

Pure NumPy so it can be unit-tested without torch.
"""
from __future__ import annotations

import numpy as np


def class_sizes(N: int, rho: float, C: int = 5, n_minority: int = 2) -> np.ndarray:
    """Step imbalance: (C - n_minority) majority classes of size rho*n_min,
    n_minority minority classes of size n_min. Minority classes are the LAST indices."""
    n_major = C - n_minority
    n_min = int(N // (n_major * rho + n_minority))
    sizes = np.array([int(rho * n_min)] * n_major + [n_min] * n_minority, dtype=np.int64)
    return sizes


def _symmetric_scaling(n: np.ndarray, r: np.ndarray, tol: float = 1e-10, max_iter: int = 10000):
    """Find symmetric E (zero diagonal) with E = diag(a) K diag(a), K_ck = n_c n_k,
    and row sums r. Returns E and the number of iterations used."""
    n = n.astype(float)
    K = np.outer(n, n)
    np.fill_diagonal(K, 0.0)
    if np.max(r) >= np.sum(r) - np.max(r):
        raise ValueError("Infeasible: largest class needs more cross edges than all others can absorb.")
    a = np.ones_like(n)
    for it in range(max_iter):
        rs = a * (K @ a)
        err = np.max(np.abs(rs - r) / r)
        if err < tol:
            break
        a = a * np.sqrt(r / rs)
    else:
        raise RuntimeError(f"Symmetric scaling did not converge (err={err:.2e}).")
    return np.outer(a, a) * K, it


def block_probabilities(sizes: np.ndarray, h: float, d_bar: float, mode: str = "controlled") -> np.ndarray:
    """C x C matrix of edge probabilities for the requested mode."""
    n = sizes.astype(float)
    C = len(n)
    if mode == "controlled":
        E_cc = 0.5 * h * n * d_bar                      # intra-class edges per class
        r = (1.0 - h) * n * d_bar                       # cross-class edge ends per class
        if h >= 1.0:
            E = np.zeros((C, C))
        else:
            E, _ = _symmetric_scaling(n, r)
        P = E / np.outer(n, n)
        np.fill_diagonal(P, 2.0 * E_cc / (n * (n - 1.0)))
    elif mode == "natural":
        N = n.sum()
        E_tot = N * d_bar / 2.0
        pairs_in = np.sum(n * (n - 1.0) / 2.0)
        pairs_out = N * (N - 1.0) / 2.0 - pairs_in
        p_in = h * E_tot / pairs_in
        p_out = (1.0 - h) * E_tot / pairs_out
        P = np.full((C, C), p_out)
        np.fill_diagonal(P, p_in)
    else:
        raise ValueError(f"unknown mode {mode}")
    if np.any(P > 1.0) or np.any(P < 0.0):
        raise ValueError("Edge probability outside [0, 1]; reduce d_bar or change h.")
    return P


def _sample_pairs_within(idx: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    """m distinct unordered pairs (i<j) drawn uniformly from nodes idx."""
    n = len(idx)
    out = set()
    while len(out) < m:
        need = int((m - len(out)) * 1.2) + 10
        i = rng.integers(0, n, need)
        j = rng.integers(0, n, need)
        keep = i != j
        for a, b in zip(i[keep], j[keep]):
            if a > b:
                a, b = b, a
            out.add((a, b))
            if len(out) >= m:
                break
    arr = np.array(sorted(out), dtype=np.int64).reshape(-1, 2)
    return idx[arr]


def _sample_pairs_between(idx_a: np.ndarray, idx_b: np.ndarray, m: int, rng: np.random.Generator) -> np.ndarray:
    out = set()
    na, nb = len(idx_a), len(idx_b)
    while len(out) < m:
        need = int((m - len(out)) * 1.2) + 10
        i = rng.integers(0, na, need)
        j = rng.integers(0, nb, need)
        for a, b in zip(i, j):
            out.add((a, b))
            if len(out) >= m:
                break
    arr = np.array(sorted(out), dtype=np.int64).reshape(-1, 2)
    return np.stack([idx_a[arr[:, 0]], idx_b[arr[:, 1]]], axis=1)


def sample_sbm_edges(y: np.ndarray, P: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Undirected SBM edges, returned in both directions as a (2, 2E) array. No self-loops."""
    C = P.shape[0]
    members = [np.flatnonzero(y == c) for c in range(C)]
    chunks = []
    for c in range(C):
        nc = len(members[c])
        m = rng.binomial(nc * (nc - 1) // 2, P[c, c])
        if m > 0:
            chunks.append(_sample_pairs_within(members[c], m, rng))
        for k in range(c + 1, C):
            nk = len(members[k])
            m = rng.binomial(nc * nk, P[c, k])
            if m > 0:
                chunks.append(_sample_pairs_between(members[c], members[k], m, rng))
    und = np.concatenate(chunks, axis=0) if chunks else np.zeros((0, 2), dtype=np.int64)
    both = np.concatenate([und, und[:, ::-1]], axis=0).T
    return np.ascontiguousarray(both)


def per_class_homophily(edge_index: np.ndarray, y: np.ndarray, C: int) -> np.ndarray:
    """Share of edge ends of class c whose other end is also class c."""
    src, dst = edge_index
    same = y[src] == y[dst]
    out = np.zeros(C)
    for c in range(C):
        mask = y[src] == c
        out[c] = same[mask].mean() if mask.any() else np.nan
    return out


def generate_csbm(
    N: int = 8000,
    rho: float = 1.0,
    h: float = 0.5,
    C: int = 5,
    n_minority: int = 2,
    d_bar: float = 10.0,
    dim: int = 32,
    s: float = 1.0,
    mode: str = "controlled",
    seed: int = 0,
    h_tol: float = 0.03,
    max_redraws: int = 20,
) -> dict:
    """Generate one graph. Returns dict with x (N, dim) float32, edge_index (2, 2E) int64,
    y (N,) int64, and metadata (target and achieved homophily, sizes, minority classes)."""
    rng = np.random.default_rng(seed)
    sizes = class_sizes(N, rho, C, n_minority)
    y = np.repeat(np.arange(C), sizes)
    rng.shuffle(y)
    n_total = len(y)

    # Features: orthonormal class directions scaled by s, plus unit Gaussian noise.
    Q, _ = np.linalg.qr(rng.standard_normal((dim, C)))
    x = s * Q[:, y].T + rng.standard_normal((n_total, dim))

    P = block_probabilities(sizes, h, d_bar, mode)
    # Per-class tolerance: max(h_tol, 3 binomial SDs of the class's same-class edge share).
    # Small classes with few edge ends cannot hit a fixed 0.03 window reliably.
    tol = np.maximum(h_tol, 3.0 * np.sqrt(h * (1.0 - h) / (sizes * d_bar)))
    for attempt in range(max_redraws):
        edge_index = sample_sbm_edges(y, P, rng)
        h_ach = per_class_homophily(edge_index, y, C)
        if mode != "controlled" or np.all(np.abs(h_ach - h) <= tol):
            break
    else:
        raise RuntimeError(f"Achieved homophily {h_ach} not within {tol} of {h} after {max_redraws} draws.")

    meta = {
        "N": int(n_total), "C": C, "rho": float(rho), "h_target": float(h), "mode": mode,
        "d_bar": d_bar, "dim": dim, "s": s, "seed": seed, "redraws": attempt,
        "class_sizes": sizes.tolist(),
        "minority_classes": list(range(C - n_minority, C)),
        "h_achieved_per_class": [float(v) for v in h_ach],
        "h_tolerance_per_class": [float(v) for v in tol],
        "isolated_nodes": int(n_total - len(np.unique(edge_index[0]))),
        "mean_degree": float(edge_index.shape[1] / n_total),
    }
    return {"x": x.astype(np.float32), "edge_index": edge_index, "y": y.astype(np.int64), "meta": meta}
