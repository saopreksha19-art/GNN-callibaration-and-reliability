"""Re-test H1-H3 (synthetic arm) and H6 under the ORIGINAL criteria (supplementary Table S1c).

Two changes were made during the study:
  (1) decision rule for H1-H3: 'CI excludes 0 in >= 2/3 of cells' -> one factorial test;
  (2) primary metric: raw minority cwECE -> prevalence-relative minority cwECE.
This script recomputes the verdicts under the original rule, with both metrics, and H6 with
the raw metric. H4, H5, H7 and H8 use neither the revised rule nor the revised metric.

Cell contrasts for the original rule (GCN, CE, after TS, E1a; 95% percentile bootstrap over
seeds, B = 4000). The plan did not fix these contrasts in writing; this is our reading of it:
  H1: each rho > 1 against rho = 1 at the same h            (15 cells, predicted increase)
  H2: each h < 0.9 against h = 0.9 at the same rho          (16 cells, two-sided)
  H3: difference-in-differences of the H1 and H2 contrasts  (12 cells, two-sided)
A hypothesis passes if at least two thirds of its cells exclude zero.

Usage (from the project folder):
    python scripts/check_original_criteria.py
Outputs: results/checkC/original_rule_cells.csv, original_rule_summary.csv,
         factorial_raw_vs_relative.csv, h6_raw_vs_relative.csv
"""
from __future__ import annotations

from math import erf, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = RES / "checkC"
B = 4000
RHOS = [1.0, 3.0, 10.0, 30.0]
HS = [0.1, 0.3, 0.5, 0.7, 0.9]


def wald(est: float, sd: float) -> float:
    return 2 * (1 - 0.5 * (1 + erf(abs(est) / sd / sqrt(2))))


def load_e1a() -> pd.DataFrame:
    d = pd.read_csv(RES / "E1a" / "metrics.csv")
    der = pd.read_csv(RES / "E1a" / "analysis" / "derived_relative.csv")
    d = d.merge(der, on=["run_id", "cal_set", "calibrator"], how="left")
    return d[(d.model == "gcn") & (d.calibrator == "ts") & (d.loss == "ce")].copy()


def original_rule(g: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(0)

    def bmean(x):
        return x[rng.integers(0, len(x), (B, len(x)))].mean(1)

    def ci(bs):
        return np.percentile(bs, [2.5, 97.5])

    rows = []
    for metric, col in (("relative", "cw_ece_min_rel"), ("raw", "cw_ece_min")):
        cell = {k: v.values for k, v in g.groupby(["rho", "h"])[col]}
        bm = {k: bmean(v) for k, v in cell.items()}
        pm = {k: v.mean() for k, v in cell.items()}
        for r in RHOS[1:]:
            for h in HS:
                lo, hi = ci(bm[(r, h)] - bm[(1.0, h)])
                rows.append(dict(metric=metric, hyp="H1", rho=r, h=h, est=pm[(r, h)] - pm[(1.0, h)],
                                 lo=lo, hi=hi, counts=lo > 0))
        for r in RHOS:
            for h in HS[:-1]:
                lo, hi = ci(bm[(r, h)] - bm[(r, 0.9)])
                rows.append(dict(metric=metric, hyp="H2", rho=r, h=h, est=pm[(r, h)] - pm[(r, 0.9)],
                                 lo=lo, hi=hi, counts=(lo > 0) | (hi < 0)))
        for r in RHOS[1:]:
            for h in HS[:-1]:
                est = (pm[(r, h)] - pm[(1.0, h)]) - (pm[(r, 0.9)] - pm[(1.0, 0.9)])
                lo, hi = ci((bm[(r, h)] - bm[(1.0, h)]) - (bm[(r, 0.9)] - bm[(1.0, 0.9)]))
                rows.append(dict(metric=metric, hyp="H3", rho=r, h=h, est=est, lo=lo, hi=hi,
                                 counts=(lo > 0) | (hi < 0)))
    cells = pd.DataFrame(rows)
    summ = cells.groupby(["hyp", "metric"]).agg(cells=("counts", "size"), pass_cells=("counts", "sum")).reset_index()
    summ["needed"] = np.ceil(summ.cells * 2 / 3).astype(int)
    summ["passes"] = summ.pass_cells >= summ.needed
    return cells, summ


def factorial(g: pd.DataFrame) -> pd.DataFrame:
    """Same model as phase5.factorial_boot: Y = mu + a log(rho) + b h + c log(rho) h."""
    def fit(x, col):
        lr, h = np.log(x.rho.values), x.h.values
        X = np.column_stack([np.ones(len(x)), lr, h, lr * h])
        return np.linalg.lstsq(X, x[col].values, rcond=None)[0]

    cells = [v.reset_index(drop=True) for _, v in g.groupby(["rho", "h"])]
    out = []
    for col in ("cw_ece_min_rel", "cw_ece_min"):
        pt = fit(g, col)
        rg = np.random.default_rng(0)
        bs = np.array([fit(pd.concat([c.iloc[rg.integers(0, len(c), len(c))] for c in cells]), col)
                       for _ in range(2000)])
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        for n, p, a, b in zip(["mu", "a_rarity", "b_homophily", "c_interaction"], pt, lo, hi):
            out.append(dict(metric=col, term=n, estimate=p, ci_low=a, ci_high=b))
    return pd.DataFrame(out)


def h6() -> pd.DataFrame:
    """BS minus CE, uncalibrated minority cwECE; regime A predicts worse (+), regime B better (-)."""
    out = []
    for exp, reg in (("E3real", "A"), ("E4", "B")):
        d = pd.read_csv(RES / exp / "metrics.csv")
        d = d[d.calibrator == "none"]
        if "cal_set" in d and d.cal_set.nunique() > 1:
            d = d[d.cal_set == "cal_match"]
        for col in ("cw_ece_min_rel", "cw_ece_min"):
            p = d[d.loss.isin(["ce", "bs"])].pivot_table(index=["dataset", "model", "rho", "seed"],
                                                         columns="loss", values=col).dropna().reset_index()
            for ds, g in p.groupby("dataset"):
                x = (g.bs - g.ce).values
                rng = np.random.default_rng(0)
                bs = rng.choice(x, (B, len(x))).mean(1)
                lo, hi = np.percentile(bs, [2.5, 97.5])
                out.append(dict(regime=reg, metric=col, dataset=ds, est=x.mean(), lo=lo, hi=hi,
                                p=wald(x.mean(), bs.std(ddof=1))))
    t = pd.DataFrame(out)
    t["dir_ok"] = np.where(t.regime == "A", t.lo > 0, t.hi < 0)
    return t


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    g = load_e1a()
    cells, summ = original_rule(g)
    fac = factorial(g)
    t6 = h6()
    cells.round(5).to_csv(OUT / "original_rule_cells.csv", index=False)
    summ.to_csv(OUT / "original_rule_summary.csv", index=False)
    fac.round(5).to_csv(OUT / "factorial_raw_vs_relative.csv", index=False)
    t6.round(5).to_csv(OUT / "h6_raw_vs_relative.csv", index=False)
    with pd.option_context("display.width", 200):
        print("=== Original per-cell rule (GCN, CE, TS) ===\n", summ.to_string(index=False))
        print("\n=== Factorial coefficients, relative vs raw ===\n", fac.round(4).to_string(index=False))
        print("\n=== H6 contrasts in the predicted direction ===\n", t6.groupby(["metric", "regime"]).dir_ok.sum())


if __name__ == "__main__":
    main()
