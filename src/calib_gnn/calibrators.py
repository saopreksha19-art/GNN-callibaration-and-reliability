"""Post-hoc calibrators (Phase 3, "Post-hoc calibration procedure"). NumPy + SciPy.

Every calibrator is fitted by minimising NLL on CALIBRATION-split logits only:
    cal.fit(logits_cal, y_cal);  probs_test = cal.predict_proba(logits_test)
GATS (graph-aware) needs torch and the graph; it lives in gats_wrapper.py.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize, minimize_scalar
from sklearn.model_selection import StratifiedKFold

EPS = 1e-12


def log_softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def softmax(z: np.ndarray) -> np.ndarray:
    return np.exp(log_softmax(z))


def _nll_and_grad_logits(z: np.ndarray, y: np.ndarray):
    """Mean NLL of softmax(z) and its gradient w.r.t. z."""
    ls = log_softmax(z)
    n = len(y)
    loss = -ls[np.arange(n), y].mean()
    g = np.exp(ls)
    g[np.arange(n), y] -= 1.0
    return loss, g / n


def _cv_select(make, lambdas, logits, y, n_splits=3, seed=0):
    """Pick the lambda with lowest mean held-out NLL by stratified k-fold INSIDE the cal split."""
    counts = np.bincount(y)
    k = int(min(n_splits, counts[counts > 0].min()))
    if k < 2:
        return lambdas[len(lambdas) // 2]
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    scores = []
    for lam in lambdas:
        s = 0.0
        for tr, te in skf.split(logits, y):
            cal = make(lam).fit(logits[tr], y[tr])
            p = cal.predict_proba(logits[te])
            s += -np.mean(np.log(np.clip(p[np.arange(len(te)), y[te]], EPS, 1)))
        scores.append(s / k)
    return lambdas[int(np.argmin(scores))]


class Uncalibrated:
    name = "none"

    def fit(self, logits, y):
        return self

    def predict_proba(self, logits):
        return softmax(logits)


class TemperatureScaling:
    """softmax(z / T); one parameter; keeps argmax (Guo et al., 2017)."""
    name = "ts"

    def fit(self, logits, y):
        def f(t):
            return _nll_and_grad_logits(logits / np.exp(t), y)[0]
        res = minimize_scalar(f, bounds=(-4.0, 4.0), method="bounded")
        self.T = float(np.exp(res.x))
        return self

    def predict_proba(self, logits):
        return softmax(logits / self.T)


class VectorScaling:
    """softmax(w * z + b); 2C parameters; may change argmax (Guo et al., 2017)."""
    name = "vs"

    def __init__(self, l2: float = 1e-3):
        self.l2 = l2

    def fit(self, logits, y):
        C = logits.shape[1]

        def f(theta):
            w, b = theta[:C], theta[C:]
            loss, g = _nll_and_grad_logits(logits * w + b, y)
            reg = self.l2 * (np.sum((w - 1) ** 2) + np.sum(b ** 2))
            gw = (g * logits).sum(0) + 2 * self.l2 * (w - 1)
            gb = g.sum(0) + 2 * self.l2 * b
            return loss + reg, np.concatenate([gw, gb])

        theta0 = np.concatenate([np.ones(C), np.zeros(C)])
        res = minimize(f, theta0, jac=True, method="L-BFGS-B")
        self.w, self.b = res.x[:C], res.x[C:]
        return self

    def predict_proba(self, logits):
        return softmax(logits * self.w + self.b)


class PredictedClassTS:
    """softmax(z_i / T_{yhat_i}) with shrinkage of log T_c toward the global TS log T_0.
    Keeps argmax. lam chosen by 3-fold CV inside the calibration split if lam is None."""
    name = "pcts"
    LAMBDAS = (0.01, 0.1, 1.0, 10.0)

    def __init__(self, lam: float | None = None, seed: int = 0):
        self.lam, self.seed = lam, seed

    def _fit_fixed(self, logits, y, lam):
        C = logits.shape[1]
        pred = logits.argmax(1)
        t0 = np.log(TemperatureScaling().fit(logits, y).T)

        def f(t):
            Tn = np.exp(t[pred])[:, None]
            z = logits / Tn
            loss, g = _nll_and_grad_logits(z, y)
            # d z_ik / d t_c = -z_ik for nodes with pred == c
            per_node = -(g * z).sum(1)
            gt = np.bincount(pred, weights=per_node, minlength=C)
            reg = lam * np.sum((t - t0) ** 2)
            return loss + reg, gt + 2 * lam * (t - t0)

        res = minimize(f, np.full(C, t0), jac=True, method="L-BFGS-B")
        self.T = np.exp(res.x)
        self.T0 = float(np.exp(t0))
        return self

    def fit(self, logits, y):
        lam = self.lam
        if lam is None:
            lam = _cv_select(lambda l: PredictedClassTS(lam=l), self.LAMBDAS, logits, y, seed=self.seed)
        self.lam_selected = lam
        return self._fit_fixed(logits, y, lam)

    def predict_proba(self, logits):
        pred = logits.argmax(1)
        return softmax(logits / self.T[pred][:, None])


class DirichletODIR:
    """Dirichlet calibration, softmax(W log p + b), with off-diagonal and intercept
    regularisation (ODIR; Kull et al., 2019). May change argmax."""
    name = "dirichlet"
    LAMBDAS = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)

    def __init__(self, lam: float | None = None, seed: int = 0):
        self.lam, self.seed = lam, seed

    def _fit_fixed(self, logits, y, lam):
        C = logits.shape[1]
        lp = log_softmax(logits)
        off = ~np.eye(C, dtype=bool)

        def f(theta):
            W = theta[:C * C].reshape(C, C)
            b = theta[C * C:]
            loss, g = _nll_and_grad_logits(lp @ W.T + b, y)
            reg = lam * (np.sum(W[off] ** 2) / (C * (C - 1)) + np.sum(b ** 2) / C)
            gW = g.T @ lp
            gW[off] += 2 * lam * W[off] / (C * (C - 1))
            gb = g.sum(0) + 2 * lam * b / C
            return loss + reg, np.concatenate([gW.ravel(), gb])

        theta0 = np.concatenate([np.eye(C).ravel(), np.zeros(C)])
        res = minimize(f, theta0, jac=True, method="L-BFGS-B")
        self.W = res.x[:C * C].reshape(C, C)
        self.b = res.x[C * C:]
        return self

    def fit(self, logits, y):
        lam = self.lam
        if lam is None:
            lam = _cv_select(lambda l: DirichletODIR(lam=l), self.LAMBDAS, logits, y, seed=self.seed)
        self.lam_selected = lam
        return self._fit_fixed(logits, y, lam)

    def predict_proba(self, logits):
        return softmax(log_softmax(logits) @ self.W.T + self.b)


class PriorCorrectionTS:
    """RQ4 only: reweight p_k by target_prior_k / train_prior_k (Bayes label-shift
    correction), then fit TS on the calibration set. target prior is estimated from the
    calibration labels (use with the prior-MATCHED calibration set)."""
    name = "prior_ts"

    def __init__(self, train_prior: np.ndarray):
        self.train_prior = np.asarray(train_prior, float)

    def _shift(self, logits):
        return logits + np.log(self.target_prior + EPS) - np.log(self.train_prior + EPS)

    def fit(self, logits, y):
        C = logits.shape[1]
        self.target_prior = np.bincount(y, minlength=C) / len(y)
        self.ts = TemperatureScaling().fit(self._shift(logits), y)
        return self

    def predict_proba(self, logits):
        return self.ts.predict_proba(self._shift(logits))


def make_calibrator(name: str, seed: int = 0, **kw):
    return {
        "none": lambda: Uncalibrated(),
        "ts": lambda: TemperatureScaling(),
        "vs": lambda: VectorScaling(),
        "pcts": lambda: PredictedClassTS(seed=seed),
        "dirichlet": lambda: DirichletODIR(seed=seed),
        "prior_ts": lambda: PriorCorrectionTS(kw["train_prior"]),
    }[name]()
