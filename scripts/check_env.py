"""Step 2: check that the environment works end to end on this machine.
Prints library versions, downloads Cora, trains a GCN for 50 epochs, and runs the core tests.
Usage:  python scripts/check_env.py
"""
from __future__ import annotations

import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main():
    print(f"Python   {sys.version.split()[0]}  ({platform.machine()}, {platform.platform()})")
    import numpy, scipy, sklearn, pandas, yaml  # noqa: E401
    import torch
    import torch_geometric
    for m in (numpy, scipy, sklearn, pandas, torch, torch_geometric):
        print(f"{m.__name__:16s} {m.__version__}")
    print(f"torch threads    {torch.get_num_threads()}   MPS available: {torch.backends.mps.is_available()} (not used)")

    from calib_gnn import datasets, splits
    from calib_gnn.train import train_torch
    t0 = time.time()
    g = datasets.load_real("cora", ROOT / "data")
    print(f"\nCora loaded in {time.time() - t0:.1f}s: {len(g['y'])} nodes, "
          f"{g['edge_index'].shape[1] // 2} undirected edges, {g['num_classes']} classes")
    sp = splits.regime_a_split(g["y"], seed=0)
    tcfg = {"hidden": 64, "lr": 0.01, "lr_gat": 0.005, "weight_decay": 5e-4,
            "max_epochs": 50, "patience": 10**9, "selection": "macro_f1", "threads": 4}
    for model in ("gcn", "gat"):
        logits, info = train_torch(g["x"], g["edge_index"], g["y"], sp, model, "ce", 0, tcfg, g["num_classes"])
        acc = (logits[sp["test"]].argmax(1) == g["y"][sp["test"]]).mean()
        print(f"{model.upper():4s} 50 epochs: {info['time_per_epoch_s'] * 1000:.1f} ms/epoch, test acc {acc:.3f}")

    print("\nRunning core tests ...")
    r = subprocess.run([sys.executable, "-m", "tests.test_core"], cwd=ROOT, capture_output=True, text=True)
    print("\n".join(line for line in r.stdout.splitlines() if line.startswith(("PASS", "FAIL")) or "passed" in line))
    if r.returncode != 0:
        print(r.stderr[-2000:])
    print("\nENVIRONMENT OK" if r.returncode == 0 else "\nTESTS FAILED - paste this output")


if __name__ == "__main__":
    main()
