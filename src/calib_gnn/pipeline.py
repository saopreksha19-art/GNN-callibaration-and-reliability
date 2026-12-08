"""One run = build graph + split -> train -> freeze logits -> calibrate -> evaluate -> store.
(Phase 3, "Experimental architecture", stages 1-5.)

Storage per experiment directory:
  runs/<id>.csv    one row per (calibration set, calibrator) for that run
  runs/<id>.npz    test-node arrays for attribution (probs per calibrator, y, h, h_tilde, deg)
  metrics.csv      union of all runs/<id>.csv, rebuilt by collect_metrics()
  done.txt         run ids already finished (enables resume after sleep / crash)
  failures.csv     runs that failed, with the error (fairness rule 5: never silently re-run)
"""
from __future__ import annotations

import csv
import json
import re
import time
import traceback
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from . import calibrators, datasets, metrics, splits, structure


@dataclass(frozen=True)
class RunSpec:
    exp: str
    dataset: str           # 'csbm' or a real dataset name
    regime: str            # 'A' or 'B'
    model: str
    loss: str
    seed: int
    rho: float = 1.0       # synthetic: class-size ratio; regime B: label ratio
    h: float = 0.5         # synthetic only
    mode: str = "controlled"   # synthetic only
    split_index: int = 0   # official split index for benchmark datasets

    @property
    def run_id(self) -> str:
        s = f"{self.exp}_{self.dataset}_{self.regime}_rho{self.rho:g}_h{self.h:g}_{self.mode}_" \
            f"{self.model}_{self.loss}_s{self.seed}_k{self.split_index}"
        return re.sub(r"[^A-Za-z0-9_.-]", "-", s)


_GRAPH_CACHE: dict = {}


def get_graph(spec: RunSpec, cfg: dict) -> dict:
    if spec.dataset == "csbm":
        key = ("csbm", spec.rho, spec.h, spec.mode, spec.seed)
        if key not in _GRAPH_CACHE:
            _GRAPH_CACHE.clear()  # synthetic graphs are cheap; keep memory small
            _GRAPH_CACHE[key] = datasets.load_synthetic(spec.rho, spec.h, spec.seed, spec.mode, **cfg["synthetic"])
        return _GRAPH_CACHE[key]
    key = ("real", spec.dataset)
    if key not in _GRAPH_CACHE:
        _GRAPH_CACHE[key] = datasets.load_real(spec.dataset, cfg.get("data_root", "data"))
    return _GRAPH_CACHE[key]


def make_split(g: dict, spec: RunSpec, cfg: dict) -> dict:
    y = g["y"]
    if spec.regime == "A":
        if g.get("official_splits"):
            tm, vm, sm = g["official_splits"][spec.split_index]
            return splits.regime_a_from_official(y, tm, vm, sm, seed=spec.seed)
        return splits.regime_a_split(y, seed=spec.seed)
    if spec.regime == "B":
        rb = cfg["regime_b"]
        small = len(y) < rb.get("small_threshold", 2500)
        return splits.regime_b_split(
            y, rho=spec.rho, seed=spec.seed,
            minority=rb.get("minority_override", {}).get(spec.dataset),
            val_size=rb["val_size_small" if small else "val_size"],
            cal_size=rb["cal_size_small" if small else "cal_size"],
            test_size=None if small else rb["test_size"])
    raise ValueError(spec.regime)


def minority_and_prior(g: dict, split: dict, spec: RunSpec):
    """Minority classes and the class prior used for rarity r (Phase 3)."""
    y, C = g["y"], g["num_classes"]
    pop_prior = np.bincount(y, minlength=C) / len(y)
    if spec.regime == "B":
        return list(split["minority_classes"]), np.asarray(split["train_prior"])
    if "meta" in g:
        return list(g["meta"]["minority_classes"]), pop_prior
    return [c for c in range(C) if pop_prior[c] < 1.0 / C], pop_prior


def _append_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    new = not path.exists()
    fields = list(rows[0].keys())
    if not new:
        with open(path) as f:
            fields = next(csv.reader(f))
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerows(rows)


def run_one(spec: RunSpec, cfg: dict, out_dir: Path, trainer) -> list[dict]:
    g = get_graph(spec, cfg)
    y, C, ei = g["y"], g["num_classes"], g["edge_index"]
    split = make_split(g, spec, cfg)
    x = g["x"]
    if g["feature_norm"] == "zscore_train":
        x = datasets.zscore_with_train(x, split["train"])

    logits, info = trainer(x, ei, y, split, spec.model, spec.loss, spec.seed, cfg["training"], C)

    minority, prior_r = minority_and_prior(g, split, spec)
    test = split["test"]
    yt = y[test]
    cal_sets = ["cal"] if spec.regime == "A" else ["cal_match", "cal_mismatch"]
    cal_names = cfg["calibrators"][spec.regime]
    n_null = cfg["evaluation"]["null_resamples"]

    deg = structure.degrees(ei, len(y))
    h_loc = structure.local_homophily(ei, y)
    h_til = structure.adjusted_local_homophily(ei, y, C)
    store = {"y": yt, "h": h_loc[test], "h_tilde": h_til[test], "deg": deg[test],
             "prior_r": prior_r, "minority": np.array(minority), "test_idx": test,
             # Frozen logits for ALL nodes + split indices: lets graph-aware calibrators
             # (GATS, HoTS) be added later without retraining.
             "logits_all": logits.astype(np.float32)}
    for k, v in split.items():
        if isinstance(v, np.ndarray) and v.dtype.kind in "iu":
            store[f"split__{k}"] = v

    rows = []
    base = {**asdict(spec), "run_id": spec.run_id, **info,
            "n_train": len(split["train"]), "n_test": len(test)}
    for cs in cal_sets:
        idx = split[cs]
        for name in cal_names:
            t0 = time.time()
            cal = calibrators.make_calibrator(name, seed=spec.seed, train_prior=split.get("train_prior"))
            cal.fit(logits[idx], y[idx])
            pt = cal.predict_proba(logits[test])
            row = {**base, "cal_set": cs, "calibrator": name, "cal_time_s": time.time() - t0}
            row.update(metrics.calibration_metrics(pt, yt, minority))
            row.update(metrics.classification_metrics(pt, yt, minority))
            if n_null:
                null = metrics.perfect_calibration_null(
                    pt, lambda p, yy: metrics.classwise_ece(p, yy, classes=minority), n_null, seed=spec.seed)
                row["cw_ece_min_null_p95"] = float(np.percentile(null, 95))
            for attr in ("T", "lam_selected"):
                if hasattr(cal, attr) and np.ndim(getattr(cal, attr)) == 0:
                    row[f"cal_{attr}"] = float(getattr(cal, attr))
            rows.append(row)
            store[f"probs__{cs}__{name}"] = pt.astype(np.float32)

    runs = out_dir / "runs"
    runs.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(runs / f"{spec.run_id}.npz", **store)
    # One CSV per run: columns may differ by calibrator/dataset (e.g. cal_T, auroc);
    # collect_metrics() unions them. Written last, so a crash never leaves half a run.
    import pandas as pd
    pd.DataFrame(rows).to_csv(runs / f"{spec.run_id}.csv", index=False)
    with open(out_dir / "done.txt", "a") as f:
        f.write(spec.run_id + "\n")
    return rows


def collect_metrics(out_dir: Path):
    """All per-run metric rows of an experiment as one DataFrame (also saved as metrics.csv)."""
    import pandas as pd
    files = sorted((Path(out_dir) / "runs").glob("*.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df.to_csv(Path(out_dir) / "metrics.csv", index=False)
    return df


def run_many(specs: list[RunSpec], cfg: dict, out_dir: Path, trainer, progress=None) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    done_path = out_dir / "done.txt"
    done = set(done_path.read_text().split()) if done_path.exists() else set()
    todo = [s for s in specs if s.run_id not in done]
    stats = {"total": len(specs), "skipped_done": len(specs) - len(todo), "ok": 0, "failed": 0}
    it = progress(todo) if progress else todo
    for spec in it:
        try:
            run_one(spec, cfg, out_dir, trainer)
            stats["ok"] += 1
        except Exception as e:  # noqa: BLE001  (logged, never silently retried)
            stats["failed"] += 1
            _append_csv(out_dir / "failures.csv", [{
                "run_id": spec.run_id, **asdict(spec), "error": f"{type(e).__name__}: {e}",
                "trace": traceback.format_exc(limit=3).replace("\n", " | ")}])
    (out_dir / "last_stats.json").write_text(json.dumps(stats, indent=2))
    return stats
