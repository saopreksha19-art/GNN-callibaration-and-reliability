"""Config loading and experiment-spec expansion."""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from .pipeline import RunSpec

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = ROOT / "configs" / "experiments.yaml") -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    frozen = ROOT / "configs" / "frozen.yaml"
    if frozen.exists():
        fz = yaml.safe_load(frozen.read_text())
        cfg["synthetic"]["s"] = fz["synthetic_s"]
        cfg["frozen"] = fz
    return cfg


def exp_config(cfg: dict, exp: str) -> dict:
    """Config with this experiment's calibrator override applied."""
    e = cfg["experiments"][exp]
    c = copy.deepcopy(cfg)
    if "calibrators" in e:
        c["calibrators"][e["regime"]] = e["calibrators"]
    if "training" in e:  # e.g. pilot check 9: selection by validation NLL
        c["training"].update(e["training"])
    return c


def expand(cfg: dict, exp: str) -> list[RunSpec]:
    e = cfg["experiments"][exp]
    specs = []
    if e.get("dataset") == "csbm":
        if "s" not in cfg["synthetic"]:
            raise RuntimeError("configs/frozen.yaml missing: run scripts/pilot.py first (it sets s).")
        for rho in e["rho"]:
            for h in e["h"]:
                for m in e["models"]:
                    for loss in e["losses"]:
                        for s in e["seeds"]:
                            specs.append(RunSpec(exp, "csbm", e["regime"], m, loss, s, float(rho), float(h), e["mode"]))
        return specs
    for ds in e["datasets"]:
        for rho in e.get("rho", [1.0]):
            for m in e["models"]:
                for loss in e["losses"]:
                    for s in e["seeds"]:
                        specs.append(RunSpec(exp, ds, e["regime"], m, loss, s, float(rho), 0.5, "real",
                                             split_index=s if e["regime"] == "A" else 0))
    return specs
