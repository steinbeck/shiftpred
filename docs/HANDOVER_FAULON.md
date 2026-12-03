# Handover: shiftpred's fast tier in faulon-ng (inner loop of the annealing)

## Why a separate tier
faulon-ng evaluates millions of graphs; its budget is about 1 ms per structure. The fast tier gives
per-carbon 13C shifts from integer Weisfeiler–Lehman environment keys and a table distilled from the
accurate tier. Since version 2 (2026-11-12, commit 49d58f7) the keys also carry the smallest ring size
through each atom; before, all ring sizes looked alike (cyclopropane got 27.2 ppm instead of −2.8).
Measured on one core for 13–32-carbon structures: 0.79–0.90 ms (Intel i9-9880H). Outputs are integers
(0.01 ppm) and byte-identical across runs and platforms (Linux/macOS, different RDKit and numpy
versions; `scripts/fast_determinism.py`). A table written with the old key definition is refused at
load time with a clear error instead of silently missing every lookup.

## Install and load
```python
import shiftpred
from shiftpred.fast import FastState
from shiftpred.graph import HeavyGraph

fp = shiftpred.load_fast()        # once per process: 1.49 M entries, ~0.8 s, a few hundred MB RAM
out = fp.predict(HeavyGraph(elements, hcounts, bonds, ids=atom_ids))
# {id: {"shift_cppm": 12873, "sigma_cppm": 140, "radius": 6, "status": "ok"}, ...}
```
Dependencies: numpy and RDKit (RDKit is asked only for aromaticity, and only when a ring carries a
double or aromatic bond). No torch.

## Incremental re-prediction after a move
```python
state = FastState(fp, graph)                          # once per walker
out = state.update(new_graph, edited_atoms=[i, j])    # recomputes only what the edit can reach
```
`new_graph` keeps atom positions (faulon-ng moves rewire bonds and change H counts on fixed heavy
atoms). `edited_atoms` = atoms whose bonds or H counts changed. Atoms whose bond labels change
indirectly (aromaticity switching along a fused ring system) are found automatically. Checked:
order raise 443/443, order lowering 488/488, rewiring 500/500 identical to a full prediction, plus a
regression test on fused aromatic systems (`tests/test_contract.py`).

## Scoring inside the energy
```python
from shiftpred.scoring import calibrated_loglik, assign
p = json.load(open(shiftpred.MODEL_DIR + "/fast/scoring.json"))     # kappa 4, nu 2, T 1, sum
preds = [(v["shift_cppm"] / 100, v["sigma_cppm"] / 100, nH, p["class_sigma"].get(cls, p["class_sigma"]["_all"]))
         for each carbon]
E = -calibrated_loglik(assign(peaks, preds), p["kappa"], p["nu"], p.get("eps", 0), p["norm"])
```
`mode="guarded"` never lets a wide sigma lower the energy. Carbons with
`status == "unknown environment"` get a broad default (128 ± 50 ppm) and must not improve the energy.

## How it was checked (criterion 4b, `docs/REPORT.md`)
293 real candidate sets — AILSA LSD solution sets, Surge isomers with the measured multiplicities
(for AILSA and BMRB compounds), and faulon-ng's own trajectories (6 problems × 1,000 visited
structures): top-1 0.952, log-loss 0.161 with the shipped table, against 0.956 / 0.131 for the
accurate tier on the same cases; on the six faulon-ng trajectories 6/6. These numbers use assignment
within H-count classes; faulon-ng's fixed assignment is scored differently.
Compact cages, cumulenes and strained bridges never raise; they come back flagged.

## Accuracy and its limit
Gold set (398 compounds, 4,078 carbons from raw FIDs): fast tier MAE 1.91 ppm (accurate tier 1.37,
HOSE 2.45). The error depends on how large an environment matched: radius 6 → 1.2 ppm, radius 3 →
1.9 ppm, radius 2 → 3.0 ppm, radius 1 → 5.7 ppm, radius 0 → 13.9 ppm. Exact keys back off coarsely
when an environment is rare (ethanol's CH2: 38.9 ppm instead of 58.3; the quaternary C of
1,1-dimethylcyclopropane: 51.9 from the radius-0 bucket that mixes cyclopropane and epoxide carbons,
accurate tier 11.9). **Treat `radius < 2` as a miss**, as faulon-ng already does for its HOSE table
(min_radius 2); radius 0–1 is 3 % of the gold carbons. If a search spends long in regions of
`low support`, re-score its finalists with the accurate tier.

## Larger tables
The unpruned v2 table (13.6 M entries, gold MAE 1.79 ppm) is kept privately. Rebuild or prune with `scripts/fast_build.py` / `scripts/fast_prune.py`.
