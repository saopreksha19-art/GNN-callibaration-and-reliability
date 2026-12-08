"""Run one experiment from configs/experiments.yaml. Resumable: finished runs are skipped.

Examples
  python scripts/run_experiment.py --exp E1a --list          # how many runs, nothing executed
  python scripts/run_experiment.py --exp E1a --limit 8       # first 8 runs only
  python scripts/run_experiment.py --exp E1a                 # everything (resumes if interrupted)
  python scripts/run_experiment.py --exp E1a --fake --limit 4   # pipeline test without torch
Filters: --models gcn mlp   --datasets cora   --losses ce
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from calib_gnn import pipeline  # noqa: E402
from calib_gnn.config import ROOT, exp_config, expand, load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--config", default=str(ROOT / "configs" / "experiments.yaml"))
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--fake", action="store_true", help="logistic-regression stand-in trainer (pipeline test)")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--datasets", nargs="*")
    ap.add_argument("--losses", nargs="*")
    ap.add_argument("--out", help="override results directory")
    a = ap.parse_args()

    cfg = load_config(a.config)
    specs = expand(cfg, a.exp)
    if a.models:
        specs = [s for s in specs if s.model in a.models]
    if a.datasets:
        specs = [s for s in specs if s.dataset in a.datasets]
    if a.losses:
        specs = [s for s in specs if s.loss in a.losses]
    if a.limit:
        specs = specs[: a.limit]

    out = Path(a.out) if a.out else ROOT / cfg["results_root"] / (a.exp + ("_FAKE" if a.fake else ""))
    print(f"{a.exp}: {len(specs)} runs -> {out}")
    if a.list:
        return

    from calib_gnn.train import train_fake, train_torch
    trainer = train_fake if a.fake else train_torch
    try:
        from tqdm import tqdm
        progress = lambda xs: tqdm(xs, desc=a.exp)  # noqa: E731
    except ImportError:
        progress = None
    stats = pipeline.run_many(specs, exp_config(cfg, a.exp), out, trainer, progress)
    df = pipeline.collect_metrics(out)
    print(stats)
    print(f"metrics rows: {len(df)}  ->  {out / 'metrics.csv'}")
    if stats["failed"]:
        print(f"WARNING: {stats['failed']} runs failed; see {out / 'failures.csv'}")


if __name__ == "__main__":
    main()
