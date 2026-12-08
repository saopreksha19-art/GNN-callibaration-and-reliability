"""Calibration and classification metrics (Phase 3, "Evaluation metrics"). Pure NumPy + sklearn.

All functions take probs of shape (n, C) and integer labels y of shape (n,).
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             f1_score, recall_score, roc_auc_score)

EPS = 1e-12


# ----------------------------------------------------------------------------- binning
def _bin_edges(values: np.ndarray, n_bins: int, adaptive: bool) -> np.ndarray:
    if not adaptive:
        return np.linspace(0.0, 1.0, n_bins + 1)
    qs = np.quantile(values, np.linspace(0.0, 1.0, n_bins + 1))
    qs[0], qs[-1] = 0.0, 1.0
    return qs


def _binned_gap(score: np.ndarray, target: np.ndarray, n_bins: int, adaptive: bool,
                total: int | None = None) -> float:
    """sum_m |B_m|/total * |mean(target in B_m) - mean(score in B_m)|."""
    total = len(score) if total is None else total
    if len(score) == 0:
        return float("nan")
    edges = _bin_edges(score, n_bins, adaptive)
    # right-closed bins, first bin includes 0
    ids = np.clip(np.searchsorted(edges, score, side="left") - 1, 0, n_bins - 1)
    err = 0.0
    for m in range(n_bins):
        sel = ids == m
        if sel.any():
            err += sel.sum() / total * abs(target[sel].mean() - score[sel].mean())
    return float(err)


# ----------------------------------------------------------------------------- calibration
def confidence_and_correct(probs: np.ndarray, y: np.ndarray):
    pred = probs.argmax(1)
    return probs.max(1), (pred == y).astype(float), pred


def ece(probs, y, n_bins: int = 15, adaptive: bool = False) -> float:
    conf, correct, _ = confidence_and_correct(probs, y)
    return _binned_gap(conf, correct, n_bins, adaptive)


def classwise_ece_per_class(probs, y, n_bins: int = 15) -> np.ndarray:
    """Per-class term of class-wise ECE (Kull et al. 2019; Nixon et al. 2019).
    Each term uses all n test nodes for class k's probability column."""
    n, C = probs.shape
    return np.array([_binned_gap(probs[:, k], (y == k).astype(float), n_bins, False, total=n)
                     for k in range(C)])


def classwise_ece_relative(probs, y, n_bins: int = 15, classes=None) -> float:
    """Class-wise ECE terms divided by each class's test prevalence, then averaged.
    The raw per-class term is bounded by roughly the class's share of nodes, so raw
    minority cwECE shrinks as a class gets rarer even when calibration gets worse
    (found in E1a, 30 Nov 2026). The relative version is comparable across rho."""
    per = classwise_ece_per_class(probs, y, n_bins)
    prev = np.bincount(y, minlength=probs.shape[1]) / len(y)
    ks = range(probs.shape[1]) if classes is None else list(classes)
    vals = [per[k] / prev[k] for k in ks if prev[k] > 0]
    return float(np.mean(vals)) if vals else float("nan")


def classwise_ece(probs, y, n_bins: int = 15, classes=None) -> float:
    per = classwise_ece_per_class(probs, y, n_bins)
    if classes is not None:
        per = per[list(classes)]
    return float(np.mean(per))


def nll(probs, y) -> float:
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y)), y], EPS, 1.0))))


def brier(probs, y) -> float:
    onehot = np.eye(probs.shape[1])[y]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def signed_gap(probs, y, mask=None) -> float:
    """Delta(S) = mean(confidence - correctness). >0 over-confident, <0 under-confident."""
    conf, correct, _ = confidence_and_correct(probs, y)
    if mask is not None:
        conf, correct = conf[mask], correct[mask]
    return float(np.mean(conf - correct)) if len(conf) else float("nan")


# ----------------------------------------------------------------------------- null band
def perfect_calibration_null(probs, metric_fn, n_resamples: int = 1000, seed: int = 0) -> np.ndarray:
    """Consistency resampling (Broecker & Smith 2007): draw labels from the model's own
    probabilities and recompute the metric. Returns the null distribution."""
    rng = np.random.default_rng(seed)
    cum = np.cumsum(probs, axis=1)
    cum[:, -1] = 1.0
    out = np.empty(n_resamples)
    for b in range(n_resamples):
        u = rng.random((probs.shape[0], 1))
        y_sim = (u > cum).sum(1)
        out[b] = metric_fn(probs, y_sim)
    return out


# ----------------------------------------------------------------------------- classification
def classification_metrics(probs, y, minority=None) -> dict:
    C = probs.shape[1]
    pred = probs.argmax(1)
    labels = list(range(C))
    out = {
        "accuracy": float(np.mean(pred == y)),
        "macro_f1": float(f1_score(y, pred, labels=labels, average="macro", zero_division=0)),
        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
    }
    if minority:
        rec = recall_score(y, pred, labels=list(minority), average=None, zero_division=0)
        out["minority_recall"] = float(np.mean(rec))
        out["minority_pred_count"] = int(np.isin(pred, list(minority)).sum())
    if C == 2:
        out["auroc"] = float(roc_auc_score(y, probs[:, 1]))
        out["auprc"] = float(average_precision_score(y, probs[:, 1]))
    return out


def calibration_metrics(probs, y, minority=None, n_bins: int = 15) -> dict:
    C = probs.shape[1]
    per = classwise_ece_per_class(probs, y, n_bins)
    conf, correct, pred = confidence_and_correct(probs, y)
    out = {
        "ece": ece(probs, y, n_bins),
        "ada_ece": ece(probs, y, n_bins, adaptive=True),
        "cw_ece": float(np.mean(per)),
        "nll": nll(probs, y),
        "brier": brier(probs, y),
        "gap_all": signed_gap(probs, y),
        "mean_conf": float(conf.mean()),
    }
    if minority:
        minority = list(minority)
        majority = [c for c in range(C) if c not in minority]
        out["cw_ece_min"] = float(np.mean(per[minority]))
        out["cw_ece_maj"] = float(np.mean(per[majority]))
        out["cw_ece_min_rel"] = classwise_ece_relative(probs, y, n_bins, minority)
        out["cw_ece_maj_rel"] = classwise_ece_relative(probs, y, n_bins, majority)
        out["prev_min"] = float(np.mean(np.isin(y, minority)))
        # direction, two views
        out["gap_pred_min"] = signed_gap(probs, y, np.isin(pred, minority))
        out["gap_pred_maj"] = signed_gap(probs, y, np.isin(pred, majority))
        out["gap_true_min"] = signed_gap(probs, y, np.isin(y, minority))
        out["gap_true_maj"] = signed_gap(probs, y, np.isin(y, majority))
    return out
