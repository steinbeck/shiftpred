# Model card — shiftpred 13C 1.2.0 (accurate and fast tier; models unchanged since 1.1.0)

Numbers below come from the frozen artefacts (`artefacts/metrics/*.json`, regenerated into
`docs/REPORT.md` by `make report`); every experiment and decision is in `DECISIONS.md`.

## Intended use
Ranking and scoring candidate constitutions in computer-assisted structure elucidation: AILSA
(candidate lists after LSD) and faulon-ng (inner loop of a stochastic search). Output per carbon:
13C shift, per-atom sigma, calibrated interval, support status. Not intended for 1H, for metal
complexes or species far outside the training distribution, or for deciding configurations
(diastereomers) — use DFT for those (`docs/HANDOVER_AILSA.md`).

## Models
- **Accurate tier** (`models/accurate`): a single local message-passing network, 6 layers × 256,
  on the heavy-atom graph (explicit H counts, bond orders, re-perceived aromaticity, ring membership,
  CIP labels, solvent one-hot), no global readout, Student-t head. It is a student distilled from a
  5-member 8×384 ensemble (E-012/E-013) because the ensemble needs 89 ms per structure. Speed:
  8.3 ms per 13–32-carbon structure on one core (4.5 ms with 4 threads), CPU, no 3D.
- **Uncertainty**: sigma = Student-t scale; intervals = Mondrian split-conformal quantiles per
  (carbon class × training-support bin) fitted on the nmrshiftdb2 validation split, times one
  raw-label factor 0.78 chosen by a pre-registered two-population rule (E-010, E-014).
  Status per carbon: `ok`, `low support`, `unknown environment`, `valence violation…`.
- **Fast tier** (`models/fast`): integer Weisfeiler–Lehman environment keys (radius 0–6; atom invariant
  includes the smallest ring size, since 2026-11-12) and a table (1.49 M entries, 31 MB) distilled
  from the accurate tier over about half a million structures with every evaluation structure
  excluded; values in 0.01 ppm; backs off to smaller radii; byte-identical across runs and platforms;
  incremental re-prediction after local edits. 0.79–0.90 ms per 13–32-carbon structure on one core;
  gold MAE 1.91 ppm.
- **Scoring** (`shiftpred.scoring.rank_candidates`, parameters in `scoring.json`): DP4-style
  posterior; peaks assigned within H-count classes; guarded Student-t evidence (a wider sigma never
  helps); parameters fitted once on 200 independent calibration problems (E-011).

## Training data (open, measured, assigned)
- nmrshiftdb2 (2026-03 dump): measured, atom-assigned 13C spectra only (calculated spectra
  removed): 27,843 training / 3,232 validation / 2,695 test spectra (scaffold-grouped split,
  final_v1, D-009). Data-quality screen (S-001) flags offsets 3.8 %, swaps 5.3 %, wrong
  structures 4.5 %, outliers 8.3 %; a disputed and a random sample were arbitrated by DFT (see
  `docs/REPORT.md`, criterion 3).
- NMRexp (CC BY 4.0): 249,783 unassigned 13C peak lists from papers ≤ 2022, used only through an
  assignment-free sorted-matching loss (admitted because it measurably helps, E-009).
- Distillation: the student is additionally fitted to the ensemble's own outputs on unlabelled
  structures (training molecules, NMRexp ≤ 2022 molecules, 100,000 COCONUT structures). These are
  outputs of the model trained on the measured data above, not external predictions; no predicted
  or calculated shift value from any other source is used anywhere.
- Excluded from every training input: gold-set compounds, structure revisions, AILSA benchmark
  truths and all candidates of the discrimination referees, Jena compounds, sealed (2024+) and
  undated records.

## Evaluation against physical measurement
| Set | What | Result (shipped accurate tier) |
|---|---|---|
| Gold set | 401 compounds (343 natural products), 4,117 carbons re-derived from raw FIDs (AILSA/nmrXiv, BMRB), IUPAC unified scale, multiplicities checked against DEPT-135/DEPT-90/HSQC | MAE 1.372 ppm (HOSE trained on the same data 2.447; vs JK19 −0.320 ppm on the 376 compounds it parses); on 93 AILSA compounds today's AILSA tables (self-hits removed) are 0.465 ppm worse |
| Jena raw data | 163 compounds, assignment-free | MAE 1.342 (HOSE 2.411) |
| Structure revisions | 82 cases settled by synthesis/X-ray | top-1 0.805, log-loss 0.330 (JK19 0.829 / 0.344, HOSE 0.683 / 0.612) |
| Real candidate sets | 293: AILSA LSD sets, Surge isomers with matching multiplicities, faulon-ng trajectories | top-1 0.956, log-loss 0.131 (JK19 0.949 / 0.196, HOSE 0.891 / 0.654) |
| Sealed holdout | NMRexp papers 2024+ (169,457 spectra), Jena papers 2024+ (26 compounds); hashes committed before scoring | MAE 1.125 / 1.352, within the retrospective CIs; 90 % coverage 0.883 / 0.898 (gold 0.914) |

## Error budget (gold set, criterion 1)
MAE 1.372 ppm = measurement noise 0.029 + referencing 0.133 + unseen environments 0.234 +
stereo/conformation 0.087 + model 0.889. Physical replicate floor on raw data 0.03 ppm; literature
replicate floor 0.59 ppm. MAE falls from 2.88 to 0.76 ppm as the training support of an
environment grows (HOSE match radius 1 → 5). All carbon classes are still data-limited on the
learning curves.

## Comparison with the reimplemented Jonas & Kuhn 2019 model (JK19, same training data)
More accurate shifts (gold MAE −0.32 ppm, P95 −0.85, worst carbon −0.71; all CIs exclude 0) and
better-calibrated candidate probabilities on real candidate sets (log-loss −0.065 [−0.108, −0.021]),
but the same top-1 rate (pooled over 375 referee cases: 0.000 [−0.029, 0.029]) — see E-018.

## Known limitations
- Aqueous samples (D2O, pH 7.4) are the hardest group (gold MAE 1.88): ionisation states are not
  represented in the input graph.
- Diastereomers: CIP features do not resolve configuration-only shift differences (E-008).
- Double-bond configuration (E/Z) is not seen by the shipped models: the E/Z bond features are
  cleared during featurisation, in training as in inference (E-023). E and Z isomers get identical
  predictions; Z-allylic carbons come out E-like (gold: 13 carbons, mean error +0.9 ppm).
- The interval factor was calibrated on raw-FID labels and checked on literature labels; intervals
  are wider than needed for clean raw data within a well-supported environment and narrower than
  needed for mis-assigned literature records.
- Commercial predictions (the values inside today's AILSA tables) were used for internal comparison
  only, never for training or distillation.
