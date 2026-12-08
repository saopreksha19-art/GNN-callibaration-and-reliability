"""Print the report's dataset-statistics table rows (Chapter 3, Table 3.1) as LaTeX.

Usage:  python scripts/dataset_table.py | tee results/dataset_table.tex
Every number is computed from the loaded graphs exactly as the experiments use them
(undirected, deduplicated, no self-loops; Computers = largest connected component).
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from calib_gnn import datasets  # noqa: E402
from calib_gnn.config import load_config  # noqa: E402
from calib_gnn.structure import graph_summary  # noqa: E402

ROWS = [  # (key, display name, regime)
    ("cora", "Cora", "A, B"),
    ("computers", "Amazon-Computers", "A"),
    ("amazon_ratings", "Amazon-ratings", "A"),
    ("roman_empire", "Roman-empire", "A"),
    ("tolokers", "Tolokers", "A"),
    ("citeseer", "CiteSeer", "B"),
    ("pubmed", "PubMed", "B"),
    ("chameleon_filtered", "Chameleon (filtered)", "B"),
    ("squirrel_filtered", "Squirrel (filtered)", "B"),
]


def main():
    cfg = load_config()
    root = ROOT / cfg["data_root"]
    print("% Name & Nodes & Edges & Classes & Mean degree & Edge h & Adjusted h & rho & Regime")
    for key, name, regime in ROWS:
        g = datasets.load_real(key, root)
        s = graph_summary(g["edge_index"], g["y"], g["num_classes"])
        print(f"{name} & {s['num_nodes']:,} & {s['num_edges_undirected']:,} & {s['num_classes']} & "
              f"{s['mean_degree']:.1f} & {s['edge_homophily']:.2f} & {s['adjusted_homophily']:.2f} & "
              f"{s['imbalance_ratio']:.1f} & {regime} \\\\".replace(",", "{,}"))


if __name__ == "__main__":
    main()
