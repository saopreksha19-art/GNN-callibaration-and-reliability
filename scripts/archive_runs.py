"""Move one dataset's finished runs out of an experiment so they are re-run (nothing is deleted).

    python scripts/archive_runs.py --exp E3real --dataset computers

Moves results/<exp>/runs/<exp>_<dataset>_* (csv, npz, cagcn files) to
results/<exp>/archive_<dataset>_<timestamp>/ and removes their ids from done.txt
(a backup done.txt.bak is kept). Then rerun: run_experiment.py --exp <exp> --datasets <dataset>.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from calib_gnn.config import load_config  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--dataset", required=True)
    a = ap.parse_args()
    out = ROOT / load_config()["results_root"] / a.exp
    runs = out / "runs"
    prefix = f"{a.exp}_{a.dataset}_"
    files = sorted(runs.glob(prefix + "*"))
    if not files:
        sys.exit(f"no files matching {runs}/{prefix}*")
    dest = out / f"archive_{a.dataset}_{time.strftime('%Y%m%d_%H%M%S')}"
    dest.mkdir()
    for f in files:
        shutil.move(str(f), dest / f.name)
    done = out / "done.txt"
    lines = done.read_text().splitlines()
    shutil.copy(done, out / "done.txt.bak")
    keep = [l for l in lines if not l.startswith(prefix)]
    done.write_text("".join(l + "\n" for l in keep))
    ids = {f.name.split(".")[0] for f in files}
    print(f"moved {len(files)} files ({len(ids)} runs) to {dest}")
    print(f"done.txt: {len(lines)} -> {len(keep)} entries (backup: done.txt.bak)")


if __name__ == "__main__":
    main()
