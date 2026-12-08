# Rarity or Structure? — GNN calibration under class imbalance and heterophily

Code for the study designed in Phases 1–3 (see the project doc, Phase 3 tab).

## Folder structure

```
configs/experiments.yaml   all experiment settings (E1a, E1b, E3syn, E3real, E4, pilot)
configs/frozen.yaml        written by the pilot (synthetic feature separation s); freezes the config
src/calib_gnn/
  synthetic.py     imbalanced cSBM, per-class homophily (Algorithm 1)        [NumPy]
  structure.py     degree, local homophily h, adjusted h_tilde, graph stats   [NumPy]
  splits.py        regime A / regime B splits + disjointness check            [NumPy]
  metrics.py       ECE, adaptive/class-wise ECE, NLL, Brier, signed gap, null band, F1 ... [NumPy]
  calibrators.py   TS, VS, predicted-class TS, Dirichlet-ODIR, prior correction [NumPy/SciPy]
  attribution.py   calibration regression + cluster bootstrap; factorial effects [NumPy/SciPy]
  datasets.py      real-dataset loaders (PyG) and preprocessing
  models.py        MLP, GCN, GraphSAGE, GAT (2-layer)                          [torch]
  losses.py        CE, weighted CE, focal, Balanced Softmax                    [torch]
  train.py         training with early stopping on validation Macro-F1         [torch]
  pipeline.py      one run: split -> train -> freeze logits -> calibrate -> evaluate -> store
  config.py        config loading and experiment-grid expansion
scripts/check_env.py       step 2: environment check
scripts/pilot.py           step 3: pilot checks 1-7, writes configs/frozen.yaml
scripts/run_experiment.py  run an experiment (resumable)
tests/test_core.py         9 tests of the NumPy core
data/                      downloaded datasets (git-ignored)
results/<EXP>/runs/        one .csv (metrics) + one .npz (test-node arrays) per run
results/<EXP>/metrics.csv  union of all runs; failures.csv lists failed runs
```

## Run order

1. `python scripts/check_env.py` — versions, Cora download, GCN/GAT timing, core tests.
2. `python scripts/pilot.py --no-real` — synthetic pilot checks (fast).
3. `python scripts/pilot.py` — full pilot including timing on all real datasets.
4. `python scripts/run_experiment.py --exp E1a --limit 8` — first batch, then inspect.
5. Full experiments: `--exp E1a`, `E1b`, `E3syn`, `E3real`, `E4`. Interrupt any time; rerunning resumes.

`--fake` on any script uses a logistic-regression stand-in instead of a GNN. It exists only to test the
pipeline without torch; its numbers mean nothing.

## Leakage guarantees built into the code

- `splits.assert_disjoint` runs on every split; calibrators only ever receive calibration-split logits.
- Early stopping uses validation only; test metrics are computed once from frozen logits.
- z-score feature normalisation uses training nodes only.
- Homophily variables use test labels but are computed after evaluation and never fed back.
- Failed runs are logged to `failures.csv`, never silently re-run.

## Not yet included (next steps)

- GATS wrapper (pilot check 8) — after checking the official code on CPU.
- Analysis and figure scripts (heatmaps, reliability diagrams, regression tables) — Phase 4, step after the pilot.
