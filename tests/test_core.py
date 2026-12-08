"""Tests for the NumPy core (no torch needed). Run:  python -m tests.test_core
Each test checks behaviour against a case where the right answer is known."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from calib_gnn import attribution, calibrators, metrics, splits, structure, synthetic  # noqa: E402


def test_generator_controlled():
    for rho, h in [(1, 0.9), (30, 0.1), (10, 0.5)]:
        g = synthetic.generate_csbm(N=8000, rho=rho, h=h, s=1.0, seed=1)
        m = g["meta"]
        assert m["minority_classes"] == [3, 4]
        assert np.bincount(g["y"]).tolist() == m["class_sizes"]
        ach = np.array(m["h_achieved_per_class"])
        assert np.all(np.abs(ach - h) <= 0.03), (rho, h, ach)
        assert abs(m["mean_degree"] - 10) < 0.5, m["mean_degree"]
        ei = g["edge_index"]
        assert np.all(ei[0] != ei[1]), "self-loop found"


def test_two_modes_switch_the_rarity_to_structure_path():
    """Natural SBM: minority nodes get much lower raw homophily (rarity -> structure path open).
    Controlled mode: raw homophily equal across classes (path closed by design).
    The E1a vs E1b contrast relies on exactly this."""
    gaps = {}
    for mode in ("natural", "controlled"):
        g = synthetic.generate_csbm(N=8000, rho=10, h=0.5, mode=mode, seed=2)
        y, ei = g["y"], g["edge_index"]
        h = structure.local_homophily(ei, y)
        minority = np.isin(y, [3, 4])
        gaps[mode] = np.nanmean(h[~minority]) - np.nanmean(h[minority])
    assert gaps["natural"] > 0.2, gaps
    assert abs(gaps["controlled"]) < 0.03, gaps


def test_adjusted_homophily_random_graph_near_zero():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 4, 3000)
    und = rng.integers(0, 3000, (2, 15000))
    und = und[:, und[0] != und[1]]
    ei = np.concatenate([und, und[::-1]], axis=1)
    assert abs(structure.adjusted_homophily(ei, y, 4)) < 0.03


def test_splits():
    y = np.repeat(np.arange(5), [3000, 3000, 3000, 100, 100])
    s = splits.regime_a_split(y, seed=0)
    n = len(y)
    assert abs(len(s["train"]) / n - 0.5) < 0.01 and abs(len(s["test"]) / n - 0.25) < 0.01
    assert np.bincount(y[s["cal"]], minlength=5)[3] in (12, 13)  # stratified
    b = splits.regime_b_split(y, rho=10, seed=0, cal_size=500, test_size=1000)
    assert np.bincount(y[b["train"]], minlength=5).tolist() == [20, 20, 20, 2, 2]
    assert b["minority_classes"] == [3, 4]
    cm = np.bincount(y[b["cal_mismatch"]], minlength=5) / 500
    assert np.allclose(cm, b["train_prior"], atol=0.01)
    assert len(b["cal_match"]) == 500 and len(b["test"]) == 1000
    try:
        splits.assert_disjoint({"a": np.array([1, 2]), "b": np.array([2, 3])})
        raise RuntimeError("leak not detected")
    except AssertionError:
        pass


def _synthetic_logits(n=4000, C=5, scale=3.0, seed=0, prior=None):
    """True posteriors p = softmax(z_true); labels drawn from p; observed logits are
    scale * z_true (scale > 1 -> over-confident, < 1 -> under-confident)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 1.2, (n, C))
    if prior is not None:
        z = z + np.log(prior)
    p = calibrators.softmax(z)
    y = (rng.random((n, 1)) > np.cumsum(p, 1)).sum(1)
    return scale * z, y, p


def test_metrics_known_cases():
    _, y, p = _synthetic_logits(scale=1.0)
    assert metrics.ece(p, y) < 0.03                 # true posteriors are calibrated
    over = calibrators.softmax(3 * np.log(p))
    assert metrics.ece(over, y) > 0.08
    assert metrics.signed_gap(over, y) > 0.05      # over-confident -> positive gap
    under = calibrators.softmax(0.4 * np.log(p))
    assert metrics.signed_gap(under, y) < -0.05
    perfect = np.eye(3)[[0, 1, 2]]
    assert metrics.nll(perfect, np.array([0, 1, 2])) < 1e-9
    assert metrics.brier(perfect, np.array([0, 1, 2])) == 0.0
    null = metrics.perfect_calibration_null(p[:60], metrics.ece, n_resamples=200)
    assert np.percentile(null, 95) > 0.05          # small n inflates ECE even when calibrated


def test_calibrators_recover_and_improve():
    z, y, _ = _synthetic_logits(scale=3.0, seed=1)
    zc, yc, zt, yt = z[:2000], y[:2000], z[2000:], y[2000:]
    ts = calibrators.TemperatureScaling().fit(zc, yc)
    assert abs(ts.T - 3.0) < 0.3, ts.T
    base = metrics.nll(calibrators.softmax(zt), yt)
    for name in ["ts", "vs", "pcts", "dirichlet"]:
        cal = calibrators.make_calibrator(name).fit(zc, yc)
        pt = cal.predict_proba(zt)
        assert np.allclose(pt.sum(1), 1.0)
        assert metrics.nll(pt, yt) < base, name
        if name in ("ts", "pcts"):
            assert np.array_equal(pt.argmax(1), zt.argmax(1)), f"{name} changed predictions"


def test_prior_correction_fixes_label_shift():
    # Train-time prior skewed, calibration/test prior uniform: logits carry the train prior.
    train_prior = np.array([0.45, 0.45, 0.04, 0.03, 0.03])
    z, y, _ = _synthetic_logits(n=6000, scale=1.0, seed=3)          # uniform-prior data
    z_shifted = z + np.log(train_prior) - np.log(0.2)              # model learned skewed prior
    zc, yc, zt, yt = z_shifted[:3000], y[:3000], z_shifted[3000:], y[3000:]
    pc = calibrators.PriorCorrectionTS(train_prior).fit(zc, yc)
    ts = calibrators.TemperatureScaling().fit(zc, yc)
    assert metrics.nll(pc.predict_proba(zt), yt) < metrics.nll(ts.predict_proba(zt), yt)


def test_attribution_recovers_planted_effect():
    rng = np.random.default_rng(5)
    rows = []
    for seed in range(10):
        n = 2000
        conf = rng.uniform(0.3, 0.99, n)
        r = rng.choice([0.5, 2.5], n)               # two class-rarity levels
        ht = rng.normal(0, 1, n)
        deg = rng.integers(1, 20, n)
        rz = (r - 1.5) / 1.0
        eta = np.log(conf / (1 - conf)) - 0.5 * rz + 0.0 * ht   # gamma_r = -0.5, gamma_h = 0
        correct = (rng.random(n) < 1 / (1 + np.exp(-eta))).astype(int)
        rows.append(pd.DataFrame({"seed": seed, "correct": correct, "conf": conf, "r": r,
                                  "h_loc": ht, "log_deg": np.log1p(deg)}))
    df = pd.concat(rows, ignore_index=True)
    out = attribution.cluster_bootstrap(df, B=100).set_index("coef")
    assert out.loc["gamma_r", "excludes_zero"] and out.loc["gamma_r", "estimate"] < -0.3
    assert abs(out.loc["beta", "estimate"] - 1.0) < 0.1


def test_factorial_effects():
    rng = np.random.default_rng(0)
    rows = []
    for rho in [1, 3, 10, 30]:
        for h in [0.1, 0.5, 0.9]:
            for s in range(10):
                rows.append({"rho": rho, "h": h, "seed": s,
                             "y": 0.02 + 0.01 * np.log(rho) - 0.03 * h + rng.normal(0, 0.005)})
    out = attribution.factorial_effects(pd.DataFrame(rows), "y", B=200).set_index("term")
    assert abs(out.loc["a_log_rho", "estimate"] - 0.01) < 0.003
    assert abs(out.loc["b_h", "estimate"] + 0.03) < 0.006
    assert not out.loc["c_interaction", "excludes_zero"] or abs(out.loc["c_interaction", "estimate"]) < 0.005


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    failed = 0
    for t in tests:
        t0 = time.time()
        try:
            t()
            print(f"PASS  {t.__name__}  ({time.time() - t0:.1f}s)")
        except Exception as e:  # noqa: BLE001
            failed += 1
            print(f"FAIL  {t.__name__}: {type(e).__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
