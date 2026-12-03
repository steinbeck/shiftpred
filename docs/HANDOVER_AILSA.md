# Handover: shiftpred's accurate tier in AILSA (candidate ranking after LSD)

## What replaces what
AILSA ranks LSD solutions with HOSE tables built from COCONUT `CNMR_SHIFTS` — values predicted by a
commercial program, which may not be redistributed. shiftpred's accurate tier is trained only on
open, measured, assigned 13C data and was evaluated on AILSA's own material without self-hits
(`docs/REPORT.md`, criteria 4 and 6):

| On AILSA's sets | shiftpred accurate | today's AILSA tables (self-hits removed) |
|---|---|---|
| 93 gold compounds (raw-FID shifts), MAE difference | −0.465 ppm [−0.607, −0.338] | (reference) |
| 142 LSD candidate sets, top-1 / log-loss | 0.951 / 0.152 | 0.880 / 1.256 |

## Install
```
pip install "shiftpred[rdkit,accurate] @ git+https://github.com/steinbeck/shiftpred@v1.2.0"
```
Models ship inside the package (`shiftpred/models/accurate`, `shiftpred/models/fast`).

## Bulk prediction (rebuilding the reference database)
`scripts/predict_bulk.py IN.sdf.gz OUT --id-field <property>` predicts every record of an SDF or
SMILES file and writes one row per carbon (molecule id, 0-based atom index as read, shift, sigma,
status, support); skipped records are listed with a reason. Run it as a Slurm array (it picks up
`SLURM_ARRAY_TASK_ID`/`SLURM_ARRAY_TASK_COUNT`) with `OMP_NUM_THREADS=1`; about 7 ms per
COCONUT-sized molecule on one Draco core. Solvent defaults to unknown, as in the fast-tier table.

## Call pattern (no SMILES round trip)
```python
import shiftpred
from shiftpred.graph import HeavyGraph
from shiftpred.scoring import rank_candidates

acc = shiftpred.load_accurate()          # once per process; 6x256 network, CPU, ~8 ms/structure on 1 core
params = shiftpred.scoring_params()      # kappa, nu, T, eps, norm, class_sigma (fitted on independent decoys)

graphs = [HeavyGraph(elements, hcounts, bonds, ids=lsd_atom_numbers) for ... in lsd_solutions]
res = acc.predict_many(graphs, [solvent] * len(graphs))      # batched
```
- Build `HeavyGraph` directly from the LSD solution: heavy atoms, explicit H counts from MULT,
  bond orders from the solution, `ids` = LSD atom numbers. Output dicts are keyed by those ids.
- `solvent`: CDCl3, CD3OD, DMSO, C6D6, Acetone, CD3CN, CD2Cl2, Pyr, D2O or `None` (unknown).
- Scale: predictions follow the literature convention (13C solvent line at its tabulated value). If
  your peak list is on the IUPAC unified scale (Ξ from the 1H reference), shift it by the solvent's
  unified-minus-solvent offset before scoring (CD3OD −1.42, DMSO +0.49, CDCl3 −0.15 ppm, D-004).

## Ranking a candidate set
```python
from shiftpred.chem import carbon_class   # needs RDKit only for the class lookup; or use your own classes
peaks = [(shift, n_H) for each observed carbon]               # from LSD MULT/SHIX; n_H None if unknown
cands = []
for g, r in zip(graphs, res):
    cs = params["class_sigma"]
    cands.append([(r[i]["shift"], r[i]["sigma"], g.hcounts[k], cs.get(cls_of(g, k), cs["_all"]))
                  for k, i in enumerate(g.ids) if g.elements[k] == "C"])
post, logev = rank_candidates(peaks, cands, params)           # posterior over the candidates
```
`rank_candidates` is exactly the scoring that produced the reported numbers (a test asserts
equality with the evaluation script). Do not refit `kappa`/`T` on your test cases.

## Status flags and uncertainty
Each carbon carries `sigma`, `status` (`ok`, `low support`, `unknown environment`,
`valence violation…`) and `support` (largest radius with ≥ 2 training environments). Do not drop
candidates on flags; the guarded score already never rewards a wide sigma. Calibrated intervals:
`shiftpred.uncertainty.interval(cal, key, mu, sigma, level)` with `cal` = `models/accurate/conformal.json`
(90 % coverage 0.914 on the gold set, 0.883 on 2024+ literature data, 0.898 on 2024+ Jena raw data).

## What to watch
- Environments absent from training: the gold-set MAE is 2.9 ppm at HOSE match radius 1 and
  0.76 ppm at radius 5; `low support` marks these carbons.
- Aqueous samples (D2O, ionised species) are the hardest group (gold MAE 1.9 ppm).
- Configuration-only differences (diastereomers) are not resolved; use DFT (qm-nmr-calc) to decide
  between stereoisomers.
- The ensemble teacher (5 × 8×384) is about 0.1 ppm more accurate but needs ~89 ms per structure; it
  is kept privately for offline re-ranking if a case needs it.
