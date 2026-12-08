"""Train / validation / calibration / test splits for the two imbalance regimes
(Phase 3, "Splits, imbalance construction and leakage controls"). Pure NumPy.

All functions return dicts of sorted int64 index arrays and are checked for
pairwise disjointness by `assert_disjoint` before anything is trained.
"""
from __future__ import annotations

import math

import numpy as np


def assert_disjoint(split: dict) -> None:
    keys = [k for k, v in split.items() if isinstance(v, np.ndarray) and v.dtype.kind in "iu"]
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            # The two alternative calibration sets in regime B may not overlap either.
            inter = np.intersect1d(split[a], split[b])
            if inter.size:
                raise AssertionError(f"Split leakage: '{a}' and '{b}' share {inter.size} nodes")


def _stratified_take(idx: np.ndarray, y: np.ndarray, frac: float, rng: np.random.Generator):
    """Take round(frac * n_c) nodes of each class from idx. Returns (taken, rest)."""
    taken = []
    for c in np.unique(y[idx]):
        members = idx[y[idx] == c]
        members = rng.permutation(members)
        k = int(round(frac * len(members)))
        taken.append(members[:k])
    taken = np.sort(np.concatenate(taken)) if taken else np.array([], dtype=np.int64)
    rest = np.setdiff1d(idx, taken, assume_unique=True)
    return taken, rest


def regime_a_split(y: np.ndarray, seed: int, fracs=(0.5, 0.125, 0.125, 0.25)) -> dict:
    """Stratified random split; all four sets share the natural class prior."""
    assert abs(sum(fracs) - 1.0) < 1e-9
    rng = np.random.default_rng(seed)
    idx = np.arange(len(y))
    f_train, f_val, f_cal, _ = fracs
    train, rest = _stratified_take(idx, y, f_train, rng)
    val, rest = _stratified_take(rest, y, f_val / (1 - f_train), rng)
    cal, test = _stratified_take(rest, y, f_cal / (1 - f_train - f_val), rng)
    split = {"train": train, "val": val, "cal": cal, "test": np.sort(test)}
    assert_disjoint(split)
    return split


def regime_a_from_official(y: np.ndarray, train_mask, val_mask, test_mask, seed: int) -> dict:
    """Keep an official benchmark split's train and test; split its validation set
    (stratified) into validation and calibration halves."""
    rng = np.random.default_rng(seed)
    train = np.flatnonzero(np.asarray(train_mask))
    val_full = np.flatnonzero(np.asarray(val_mask))
    test = np.flatnonzero(np.asarray(test_mask))
    val, cal = _stratified_take(val_full, y, 0.5, rng)
    split = {"train": train, "val": val, "cal": np.sort(cal), "test": test}
    assert_disjoint(split)
    return split


def default_minority_classes(C: int) -> list[int]:
    """Step-imbalance convention: the last class indices are minority. GraphENS/TAM code
    (checked 30 Nov 2026) uses the last 3 classes for Cora (C=7) and CiteSeer (C=6) and the
    last 2 for PubMed (C=3); we use floor(C/2) for other datasets. PubMed is overridden
    in configs/experiments.yaml (regime_b.minority_override)."""
    return list(range(C - C // 2, C))


def _draw_with_proportions(pool: np.ndarray, y: np.ndarray, props: np.ndarray, size: int,
                           rng: np.random.Generator) -> np.ndarray:
    C = len(props)
    want = np.floor(props * size).astype(int)
    # distribute the remainder to the largest fractional parts
    rem = size - want.sum()
    order = np.argsort(-(props * size - want))
    want[order[:rem]] += 1
    out = []
    for c in range(C):
        members = pool[y[pool] == c]
        if len(members) < want[c]:
            raise ValueError(f"Class {c}: need {want[c]} nodes, pool has {len(members)}")
        out.append(rng.choice(members, want[c], replace=False))
    return np.sort(np.concatenate(out))


def regime_b_split(y: np.ndarray, rho: float, seed: int, minority=None,
                   n_major_train: int = 20, val_size: int = 500,
                   cal_size: int = 500, test_size: int | None = 1000) -> dict:
    """Label-sampling imbalance, aligned with the GraphENS/TAM code (pilot check 10):
    majority classes get 20 training labels, minority classes floor(20/rho); the
    validation set is drawn uniformly (natural prior), like PyG's public 500-node
    validation set. Returns train, val, cal_mismatch (training prior), cal_match
    (natural prior) and test (natural prior)."""
    rng = np.random.default_rng(seed)
    C = int(y.max()) + 1
    minority = default_minority_classes(C) if minority is None else list(minority)
    n_train = np.array([max(1, int(n_major_train / rho)) if c in minority else n_major_train
                        for c in range(C)])

    train = []
    for c in range(C):
        members = rng.permutation(np.flatnonzero(y == c))
        if len(members) < n_train[c]:
            raise ValueError(f"Class {c} too small for training ({len(members)} < {n_train[c]})")
        train.append(members[:n_train[c]])
    train = np.sort(np.concatenate(train))
    pool = np.setdiff1d(np.arange(len(y)), train)
    val = np.sort(rng.choice(pool, val_size, replace=False))
    pool = np.setdiff1d(pool, val)
    prior_L = n_train / n_train.sum()

    # Draw the two alternative calibration sets first (equal size), then the test set.
    cal_mismatch = _draw_with_proportions(pool, y, prior_L, cal_size, rng)
    pool = np.setdiff1d(pool, cal_mismatch)
    cal_match = np.sort(rng.choice(pool, cal_size, replace=False))
    pool = np.setdiff1d(pool, cal_match)
    if test_size is None or test_size >= len(pool):
        test = pool
    else:
        test = np.sort(rng.choice(pool, test_size, replace=False))

    split = {"train": train, "val": val, "cal_mismatch": cal_mismatch,
             "cal_match": cal_match, "test": test,
             "minority_classes": minority, "train_prior": prior_L}
    assert_disjoint(split)
    return split
