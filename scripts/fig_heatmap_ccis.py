"""Re-draw the E1a heatmap figure at Springer CCIS print size (text width 12.2 cm),
so that every letter is at least 6 pt in print. Same data and values as phase5.py (_b0):
mean minority relative cwECE after TS over seeds, per model, rho and h.

Usage:  python scripts/fig_heatmap_ccis.py
Output: results/phase5/figures/fig_e1a_heatmaps_ccis.pdf (+ .png) and the plotted values as CSV.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import phase5  # noqa: E402

TEXTWIDTH_IN = 12.2 / 2.54          # LNCS/CCIS text width, so the figure is placed at 100 % scale
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})

e1 = phase5.load("E1a")
ts = e1[e1["calibrator"] == "ts"]
models = [m for m in ("mlp", "gcn", "sage", "gat") if m in set(ts["model"])]
pivs = [ts[ts["model"] == m].pivot_table(index="rho", columns="h", values="cw_ece_min_rel", aggfunc="mean")
        for m in models]
vmax = max(np.nanmax(p.values) for p in pivs)
titles = {"mlp": "MLP", "gcn": "GCN", "sage": "GraphSAGE", "gat": "GAT"}

fig, axes = plt.subplots(2, 2, figsize=(TEXTWIDTH_IN, 4.3), sharex=True, sharey=True,
                         gridspec_kw={"hspace": 0.28, "wspace": 0.08})
for ax, m, p in zip(axes.flat, models, pivs):
    im = ax.imshow(p.values, origin="lower", cmap="viridis", vmin=0, vmax=vmax, aspect="auto")
    ax.set_xticks(range(p.shape[1]), [f"{v:g}" for v in p.columns])
    ax.set_yticks(range(p.shape[0]), [f"{v:g}" for v in p.index])
    ax.set_title(titles[m])
    for i in range(p.shape[0]):
        for j in range(p.shape[1]):
            v = p.values[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if v < 0.6 * vmax else "black")
for ax in axes[1]:
    ax.set_xlabel("homophily $h$")
for ax in axes[:, 0]:
    ax.set_ylabel(r"imbalance ratio $\rho$")
cb = fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.85, pad=0.02)
cb.set_label("minority relative cwECE", fontsize=8)
cb.ax.tick_params(labelsize=7)

out = ROOT / "results" / "phase5" / "figures"
out.mkdir(parents=True, exist_ok=True)
fig.savefig(out / "fig_e1a_heatmaps_ccis.pdf", bbox_inches="tight")
fig.savefig(out / "fig_e1a_heatmaps_ccis.png", dpi=300, bbox_inches="tight")
pd.concat({m: p for m, p in zip(models, pivs)}).to_csv(out / "fig_e1a_heatmaps_ccis_values.csv")
w, h = fig.get_size_inches()
print(f"wrote {out / 'fig_e1a_heatmaps_ccis.pdf'}  (canvas {w * 2.54:.1f} x {h * 2.54:.1f} cm; smallest font 7 pt)")
print(pd.concat({m: p.round(3) for m, p in zip(models, pivs)}).to_string())
