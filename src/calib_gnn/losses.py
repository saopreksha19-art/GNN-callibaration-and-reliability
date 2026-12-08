"""Imbalance losses (Phase 3). All take logits (n, C), labels (n,), and training
class counts (C,) and return a scalar mean loss."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def ce(logits, y, counts):
    return F.cross_entropy(logits, y)


def weighted_ce(logits, y, counts):
    """w_c = n_L / (C n_c). F.cross_entropy with `weight` divides by the summed weights of
    the batch, so the loss scale stays comparable to plain CE."""
    counts = counts.clamp(min=1).float()
    w = counts.sum() / (len(counts) * counts)
    return F.cross_entropy(logits, y, weight=w)


def focal(logits, y, counts, gamma: float = 2.0):
    logp = F.log_softmax(logits, dim=1).gather(1, y[:, None]).squeeze(1)
    p = logp.exp()
    return -(((1 - p) ** gamma) * logp).mean()


def balanced_softmax(logits, y, counts):
    """Ren et al. (2020): add log class counts to the logits during TRAINING only.
    Inference uses plain softmax(logits)."""
    return F.cross_entropy(logits + counts.clamp(min=1).float().log(), y)


LOSSES = {"ce": ce, "wce": weighted_ce, "focal": focal, "bs": balanced_softmax}
