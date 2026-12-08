"""Training one model (Phase 3 recipe). Returns frozen logits for ALL nodes.

Early stopping and checkpoint selection use the VALIDATION split only:
best = highest val Macro-F1, ties broken by lower val NLL (or NLL first if
selection='nll', used by pilot check 9).
"""
from __future__ import annotations

import copy
import random
import time

import numpy as np
from sklearn.metrics import f1_score


def set_seed(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def train_torch(x: np.ndarray, edge_index: np.ndarray, y: np.ndarray, split: dict, model_name: str,
                loss_name: str, seed: int, tcfg: dict, num_classes: int) -> tuple[np.ndarray, dict]:
    import torch
    import torch.nn.functional as F

    from .losses import LOSSES
    from .models import build_model

    set_seed(seed)
    torch.set_num_threads(tcfg.get("threads", torch.get_num_threads()))
    X = torch.as_tensor(x, dtype=torch.float32)
    EI = torch.as_tensor(edge_index, dtype=torch.long)
    Y = torch.as_tensor(y, dtype=torch.long)
    tr = torch.as_tensor(split["train"], dtype=torch.long)
    va = torch.as_tensor(split["val"], dtype=torch.long)
    counts = torch.bincount(Y[tr], minlength=num_classes)

    model = build_model(model_name, X.shape[1], num_classes, tcfg.get("hidden", 64))
    lr = tcfg["lr_gat"] if model_name == "gat" else tcfg["lr"]
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=tcfg["weight_decay"])
    loss_fn = LOSSES[loss_name]
    selection = tcfg.get("selection", "macro_f1")
    y_val = y[split["val"]]

    best_key, best_state, best_epoch, bad = None, None, -1, 0
    t0 = time.time()
    epoch = 0
    for epoch in range(tcfg["max_epochs"]):
        model.train()
        opt.zero_grad()
        out = model(X, EI)
        loss = loss_fn(out[tr], Y[tr], counts)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite loss at epoch {epoch}")
        loss.backward()
        opt.step()

        model.eval()
        with torch.no_grad():
            out = model(X, EI)
            val_nll = float(F.cross_entropy(out[va], Y[va]))
            pred = out[va].argmax(1).numpy()
        f1 = f1_score(y_val, pred, labels=list(range(num_classes)), average="macro", zero_division=0)
        key = (f1, -val_nll) if selection == "macro_f1" else (-val_nll, f1)
        if best_key is None or key > best_key:
            best_key, best_state, best_epoch, bad = key, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            bad += 1
            if bad >= tcfg["patience"]:
                break
    train_time = time.time() - t0
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits = model(X, EI).numpy().astype(np.float64)
    info = {"best_epoch": best_epoch, "epochs_run": epoch + 1, "train_time_s": train_time,
            "time_per_epoch_s": train_time / (epoch + 1)}
    return logits, info


def train_fake(x: np.ndarray, edge_index: np.ndarray, y: np.ndarray, split: dict, model_name: str,
               loss_name: str, seed: int, tcfg: dict, num_classes: int) -> tuple[np.ndarray, dict]:
    """Pipeline test double (no torch): multinomial logistic regression on [x, mean of
    neighbour x] for GNN names, on x alone for 'mlp'. Only for testing the pipeline."""
    from sklearn.linear_model import LogisticRegression

    feats = x
    if model_name != "mlp":
        n = len(y)
        agg = np.zeros_like(x)
        np.add.at(agg, edge_index[1], x[edge_index[0]])
        deg = np.bincount(edge_index[1], minlength=n)[:, None]
        feats = np.hstack([x, agg / np.maximum(deg, 1)])
    t0 = time.time()
    clf = LogisticRegression(max_iter=300, C=1.0, class_weight="balanced" if loss_name != "ce" else None)
    clf.fit(feats[split["train"]], y[split["train"]])
    logits = np.full((len(y), num_classes), -30.0)
    logits[:, clf.classes_] = clf.decision_function(feats) if num_classes > 2 else \
        np.column_stack([-clf.decision_function(feats) / 2, clf.decision_function(feats) / 2])
    return logits, {"best_epoch": 0, "epochs_run": 1, "train_time_s": time.time() - t0, "time_per_epoch_s": 0.0}
