# DECISIONS — experiments, decisions and their evidence

Each entry: date, question, what was measured (script + artefact), result (numbers), decision.
Newest at the bottom. Numbers are pasted from artefacts, never retyped from memory.

## D-001 (2026-11-09) Where computation and private material live
- Question: where to run and store benchmark/private material.
- Evidence: Sheldon has 80 cores, 373 GB RAM, 2× V100-32GB, 15 TB free; Jena raw data already there
  and may not leave it. Draco (A100) reachable via Sheldon.
- Decision: Sheldon is the primary execution host. Private data, bench and per-item artefacts in
  `/mnt/raid_drive/chris/shiftprediction-private/` (mode 700). Code in git (vitus working copy,
  bare repo on Sheldon). Only aggregate metrics enter the repository.

## D-002 (2026-11-09) AILSA answer material never on Sheldon
- Question: can benchmark answer keys (AILSA truth structures, assignments, exclusion lists
  containing their InChIKeys, labelled candidate sets) live on Sheldon?
- Evidence: Sheldon is AILSA's blind-benchmark compute host (`case-uat-results*` there); AILSA's
  blindness rests on answer files being physically absent during runs (lucy-ng
  `docs/BENCHMARK.md`, "How blindness is enforced"; `assign.py` header: "Never copy this
  folder's outputs to the compute host"). Runs execute as the same user, so mode 700 is no barrier.
- Decision: everything that encodes AILSA answers lives on **ponder**
  (`~/shiftprediction-private/`, 700): AILSA gold entries, labelled 4b sets, exclusion lists,
  sealed list, training sets after exclusion, predictions and per-item scores. Sheldon keeps
  public raw downloads (nmrshiftdb2, NP-MRD), the MariaDB import, and the Jena raw-data
  processing (Jena material never leaves Sheldon; its per-item scores travel as numbers keyed by
  salted hashes). Draco may be used for GPU training on exclusion-applied sets.
  This supersedes the "Sheldon is primary" part of D-001.

## D-003 (2026-11-09) Raw 13C processing conventions (verified on one AILSA 13C dataset, CD3OD)
- Measured: nmrglue pipeline vs TopSpin's own processed spectrum (pdata/1/1r).
  Frequency axis of nmrglue `fft`+`rev` sits one point below TopSpin; corrected with
  `nu_k = SFO1 + SW/2 - (k+1)·SW/N` (axis difference to TopSpin then 0.006 Hz). Phase: after
  reversal apply operator phases with inverted sign: correlation with 1r **r = 0.998**
  (other conventions 0.62–0.98). Noise from baseline MAD (diff-based estimates are biased low
  after zero filling). With these, all 13 analyte peaks agree with TopSpin's to 0.01 ppm.
- Decision: `shiftpred.gold.process` uses these conventions; operator phases used when present,
  ACME autophase otherwise. Operator referencing is never used for gold shifts (see D-004).

## D-004 (2026-11-09, preliminary) Unified scale vs. solvent-signal referencing differ by solvent
- Measured: for 152 AILSA datasets the operators' 13C/1H reference ratio (procs SF) compared
  with Xi = 25.145020 %. Median deviation (ppm): CDCl3 −0.01 (n=74), CD3OD −1.41 (n=35, half at
  −1.44, half at 0), DMSO +0.57 (n=17), pyridine −0.23 (n=9), acetone −0.44 (n=4), CD3CN −0.41 (n=3).
  That dataset (CD3OD): Xi transfer from the 1H residual solvent line puts every 13C peak 1.47 ppm
  below the operator's solvent-referenced scale (CD3OD septet at 47.58 instead of 49.05).
- Interpretation (to be confirmed on the full gold set): conventional 13C referencing to the
  solvent line (CD3OD 49.00, DMSO 39.52) and the IUPAC unified scale (Xi from 1H TMS) are not
  equivalent outside CDCl3; the literature (and hence the training data) mostly use the
  solvent convention.
- Decision: gold shifts are stored on the unified scale (as the goal requires) AND on the
  13C-solvent scale; the per-solvent offset is measured on the gold set and reported as the
  referencing term of the error budget. Predictions are compared on the scale the training
  data use, with the offset applied explicitly and documented.

## E-001 (2026-11-09) NP-MRD "literature" peak lists duplicate nmrshiftdb2
- Script `scripts/npmrd_format_check.py`; artefact Sheldon `data/e001/npmrd_format_check.json`.
- NP-MRD 1D peak-list files fall into format families: comma `C,1,…` (493,747 files, predicted
  NMR-Pred spectra), tab A `atom_id\tatom_symbol` (16,518; 8,259 with 13C; IDs 200,560–403,597),
  tab B `atom_id\tsymbol` (22,066; 11,143 with 13C; IDs 474,662–835,549; some 1H rows garbage,
  e.g. 0.04 ppm), `#rdkit` (4,841).
- Against nmrshiftdb2 measured spectra of the same full InChIKey: tab A 184 spectra / 3,777 atoms,
  median |Δ| **0.00** ppm (3.0 % > 3 ppm); tab B 283 / 5,084, median **0.00** (5.9 % > 3 ppm).
- Decision: where they overlap, NP-MRD literature-type entries are copies of nmrshiftdb2 →
  deduplicate across sources on InChIKey and never treat them as independent replicates.
  Whether the non-overlapping NP-MRD entries add value is a separate, later experiment.

## E-002 (2026-11-09) Replicate noise in nmrshiftdb2 (first estimate)
- Script `scripts/noise_floor.py`; artefact ponder `artefacts/floor/nsdb_replicates.json`.
- 375 pairs of measured spectra with the same constitution and solvent; 35 exact copies dropped.
  Same stereo (210 pairs, 1,560 carbons): replicate median |Δ| 0.20 ppm, per-measurement floor
  MAE 0.59 ppm (0.45 after removing each pair's median offset; 0.55 assignment-free), P95 |Δ| 3.0,
  22 % of carbons > 1 ppm. Diastereomer pairs (98 pairs, 1,337 carbons): floor-equivalent 1.07,
  P95 6.3.
- Reading: training labels carry ~0.5 ppm MAE of noise with a heavy tail (errors, swaps, wrong
  structures), far above a clean physical floor. To be complemented by raw-data replicates.

## B-001 (2026-11-09) HOSE baseline on identical data (dev split)
- `scripts/hose_baseline.py`, hosegen CDK-compatible codes, radii 5→1, mean of matches,
  fallback = training mean of the fine carbon class (0.13 % of valid atoms).
- dev0 split: valid MAE **3.069**, test MAE **2.999** ppm (scaffold-grouped split).

## D-005 (2026-11-09) Gold-set inclusion rule
- A compound enters the gold set when ≥ 60 % of its carbon rows and ≥ 5 carbons are verified:
  re-derived from the raw FID within 0.20 ppm of the assigned value, SNR ≥ 5, H count not
  contradicted by DEPT-135 or (edited) HSQC. Only verified atoms are scored.
- AILSA part (`scripts/gold_ailsa.py`): 162 assigned cases → 136 with a 13C-type 1D experiment
  → 104 compounds, 1,677 verified atoms. HSQC checks use the operator-processed 2rr with a
  resolution-aware 13C tolerance (max(0.4, 2·F1 point spacing)); DEPT-135 has precedence.

## D-006 (2026-11-09) Published 2D model to reimplement: Jonas & Kuhn 2019
- Reason: architecture fully described in the open text (PMC6684566); code licence absent.
- Deviations: element set extended (+Br, I, Si, B, Se), max 160 atoms incl. H (paper 64),
  optimiser not given in the paper (Adam 1e-4). Script `scripts/train_jk19.py`, trained on Draco.

## D-007 (2026-11-09) Sealed-holdout design (criterion 5)
- Evidence: the nmrshiftdb2 SQL dump ends 2022-06-07; DataCite DOIs (10.18716) carry years only up
  to 2021; 227 measured 13C records were deposited after the dump, dates unknown.
- Decision: sealed = (a) NMRexp 13C rows whose source DOI was published from 2024 (year from the
  publisher's DOI pattern, else Crossref): 188,508 rows / 7,465 DOIs; (b) Jena compounds from
  papers of 2024 onwards: 40 (not processed until the final run). Undated rows (NMRexp 13,762;
  nmrshiftdb2 227) are excluded from training and from the sealed set. Hashes committed in
  `artefacts/metrics/sealed_commitments.json` (commit aff8a8f) before any sealed record was read.

## E-003 (2026-11-09) First accurate-tier model (dev0) vs HOSE
- dev0: local MPNN, 5 layers × 256, Student-t loss, solvent one-hot, CIP stereo features, 40 epochs
  on ponder CPU (dev split; exclusions then: AILSA truths only). nmrshiftdb2 valid MAE 1.473,
  test 1.511 (HOSE 3.069 / 2.999).
- AILSA gold (101 compounds, 1,483 raw-verified carbons, 13C-solvent scale): MAE 1.156 vs 2.249,
  P95 3.84 vs 8.55, worst carbon/molecule 3.84 vs 8.41; paired MAE difference −1.093
  [−1.269, −0.910] (`artefacts/eval/gold_dev0/metrics.json`).
- 4a revisions (45 cases, κ/ν by 5-fold CV): top-1 0.756 vs 0.511, log-loss 0.400 vs 0.728,
  ECE 0.071 vs 0.280; paired top-1 +0.244 [0.089, 0.400], log-loss −0.328 [−0.605, −0.093].
  Caveat: 3 of 76 revision structures were in dev0's training data (fixed in final models).
- Coverage of conformal 90 % intervals (calibrated on nmrshiftdb2 valid) on gold: 0.948 → too
  wide on clean raw-data labels; recalibration on screened data to be tested.

## E-004 (2026-11-09) Physical noise floor from raw replicate spectra (Jena)
- `scripts/floor_jena_replicates.py` (Sheldon; artefact `data/jena/floor_replicates.json`).
- 95 pairs of raw 13C measurements of the same compound and solvent (pre-2024 papers), 1,032
  carbons, each processed by the verified pipeline and matched to the published line list.
- Per-measurement floor MAE: unified scale 0.023 ppm (offset-free 0.013; P95 |Δ| 0.15),
  13C-solvent scale 0.029 ppm (offset-free 0.013). By shift region (unified): sp3 0.021,
  sp3-X 0.021, aromatic/olefinic 0.027, C=X 0.027.
- Reading: raw-derived gold values are reproducible to ~0.03 ppm; literature labels (E-002,
  0.59 ppm) are ~20× noisier. Gold-set reference noise is negligible in the error budget.

## E-005a (2026-11-09) Architecture variants (dev0 split, seed 0, Draco A100, ~10 min each)
valid / test MAE (ppm): base 5×256 1.472/1.486; 4 layers 1.545/1.580; 6 layers 1.430/1.459;
hidden 384 1.440/1.473; no solvent input 1.463/1.483; no stereo features 1.455/1.485; L1 loss
1.455/1.481; 60 epochs 1.476/1.495. Depth helps; solvent/stereo/loss changes are within single-seed
noise on the overall nmrshiftdb2 split and must be judged on targeted subsets and the referees.
Follow-up: 7, 8 layers, 6×384, 7×384 (array 9289317+).

## E-005b (2026-11-09) NP-MRD literature data and depth — single seeds are too noisy to decide
- Gold (101 cpds): MAE nsdb-only 5×256 1.148, nsdb+NP-MRD 1.104, nsdb-only 8×256 1.104; worst
  carbon/molecule 3.87 / 3.45 / 3.71; paired nsdb − nsdb+NP-MRD MAE 0.044 [−0.016, 0.101] (n.s.).
- 4a (45): top-1 0.844 / 0.778 / 0.756, log-loss 0.54 / 0.48 / 0.58 (all differences n.s.).
- 4b partial (37 AILSA LSD sets): top-1 0.973 / 0.946 / 0.919, log-loss 0.13 / 0.48 / 0.42.
- Reading: seed-to-seed variation dominates at these sample sizes; decide on 5-seed ensembles.
- NP-MRD tabA/tabB (17,861 spectra of constitutions absent from nmrshiftdb2) were imported by the
  Wishart lab on 2021-06-20 (spectrum pages) → pre-2024, eligible; solvent unknown; dev0 scores
  them at MAE 2.11–2.14 with 22 % of spectra offset > 1 ppm (consistent with missing solvent).

## E-006 (2026-11-09) 5-seed ensembles (8×384, lr 5e-4, 40 epochs): NP-MRD adds no measurable gain
- Draco array 9289344; ensembles `artefacts/models/e006/ens_{nsdb,npmrd}` (ponder).
- nmrshiftdb2 test (dev1 split): ensemble MAE 1.307 (single best member ~1.39; dev0 1.511).
- Gold (101): MAE 0.993 (nsdb) vs 0.985 (+NP-MRD), difference 0.007 [−0.038, 0.048] n.s.; worst
  carbon 3.43 vs 3.27; vs HOSE −1.256 [−1.435, −1.066].
- 4a (45): top-1 0.844 vs 0.756, log-loss 0.40 vs 0.49, ECE 0.063 vs 0.166 (difference n.s.).
- 4b partial (37): top-1 1.000 vs 1.000.
- Gold 90 % coverage 0.960 / 0.948 (intervals too wide; calibration on noisy literature labels).
- Provisional decision: architecture 8×384; NP-MRD not admitted unless the full gold set (with
  BMRB/Jena natural products) shows a gain.

## S-001 (2026-11-09) Data-quality screen of nmrshiftdb2 training spectra (criterion 3)
- 5-fold scaffold-grouped out-of-fold predictions (dev0 architecture), `scripts/screen_data.py`,
  artefacts ponder `data/quality/{flags.tsv,summary.json}`.
- 28,712 spectra / 295,971 carbons: referencing offset 3.75 %, swapped assignment 5.31 %, wrong
  structure / wholesale misassignment 4.55 %, single outlier carbon 8.31 %; any flag 20.2 %.
- DFT arbitration list: 83 records ≤ 22 heavy atoms (15 per flag type + 30 random unflagged),
  `data/quality/dft_input.jsonl`, sent to Draco (qm-nmr-calc) — verdicts pending.

## E-007 (2026-11-09) Coverage on two label populations (criterion 8)
- Ensemble ens_nsdb, conformal per carbon class fitted on nmrshiftdb2 valid (literature labels).
- Gold (raw labels, 101 cpds): coverage at nominal 0.5/0.8/0.9/0.95 = 0.564/0.878/0.960/0.981.
- NMRexp 2022–2023 retrospective proxy for the sealed set (2,710 spectra, assignment-free,
  `scripts/eval_nmrexp.py`): 0.548/0.829/0.910/0.951; MAE 1.28 (novel constitutions 1.29).
- Reading: the same intervals over-cover clean raw data by ~5 points relative to literature data.
  Both must land in 0.87–0.93: a single scaling of the conformal quantile can only just satisfy both;
  decision deferred to the final model and full gold set (options: one scale factor; or a
  documented gold calibration/test split for the clean-label factor).

## E-008 (2026-11-09) Stereo: CIP labels do not resolve diastereomers
- Out-of-fold diastereomer pairs in the training split (50 pairs, 781 carbons; `stereo_pairs_oof.py`):
  mean |Δ_meas| 1.52 ppm; dev0 MAE on Δ 1.70 (worse than predicting Δ = 0), explained −0.12; for
  |Δ_meas| ≥ 1 ppm (304 carbons) sign agreement 0.46, r = −0.15. (Earlier 10-pair estimate of 24 %
  explained was noise.)
- 4a by kind (ens_nsdb): constitutional revisions 30/32, stereo-only revisions 8/13 (chance 6.5/13).
- No-stereo variant: valid MAE 1.455 vs 1.472 base (E-005a).
- Decision: stereo features give no measurable benefit; kept for now (neutral), the error budget's
  stereo/conformation term is real and unaddressed by the model. Configuration questions → DFT.

## D-008 (2026-11-09) NP-MRD depositions not usable as gold source (for now)
- 14,384 deposited experiment archives (2,288 NPs; 1,983 with a raw 13C 1D); only 49 NPs also have
  an atom-assignment table with >= 3 carbons; of those, 28 carry Bruker 13C FIDs.
- `scripts/gold_npmrd_deposits.py`: 29 tables have atom numbers that do not point to carbons of the
  NP-MRD structure (different numbering), 10 processed compounds match the deposited values to raw
  peaks only sporadically (0–5 of 7–24 carbons), no deposit contains a processed HSQC.
- Decision: not used for the gold set; noted as a possible assignment-free source (1,983 NPs with
  raw 13C, 1,710 with HSQC FIDs) if atom-level assignment from 2D raw data is built later.

## D-009 (2026-11-09) Final exclusions and split (final_v1)
- Exclusion lists (InChIKey first block, ponder `bench/exclusions/`): AILSA benchmark truths (257),
  AILSA gold, structure revisions (76, original + revised), Jena compounds (267), faulon-ng truths (6),
  all harvested BMRB metabolomics entries (604) — 1,192 unique; plus sealed/undated record ids.
- `data/splits/nsdb_final_v1.tsv` (sha256 b2fb45af…): train 27,843 / valid 3,232 / test 2,695 spectra;
  1,147 excluded by constitution, 73 as sealed/undated.
- Trained on it: final accurate ensemble (5 × 8×384, Draco 9289452), JK19 reimplementation
  (9289451), HOSE baseline (ponder `artefacts/models/hose_final_v1`).

## E-010 (2026-11-09) Final-split ensembles; discrimination calibration; interval scale
- final_v1 (5 × 8×384, stereo features): nsdb test MAE 1.307; no-stereo twin 1.305.
- Gold (AILSA 101): MAE 1.020 vs HOSE (same data) 2.242, paired −1.222 [−1.405, −1.026].
- Jena assignment-free stratum (Sheldon, 162 cpds): MAE 1.441 vs HOSE 2.440; cov90 0.911.
- 4a (45) with CV-fitted κ, ν and posterior temperature T, fair tie handling: final_v1 top-1 0.822,
  log-loss 0.539, ECE 0.063; no-stereo 0.778 / 0.612; HOSE 0.633 / 0.675. final_v1 − HOSE: top-1
  +0.333 [0.178, 0.489] (significant), log-loss −0.136 [−0.452, +0.326] (NOT significant: three
  confidently wrong cases — hyperelodione D ll 10.1, cryptocaryol A 4.7, aquatolide 3.0 — dominate).
  A uniform background component in the per-atom likelihood (ε grid 0/0.01/0.05) did not help.
- 4b partial (81: 65 AILSA LSD, 6 faulon-ng, 10 Surge; earlier code without T): top-1 0.975 vs 0.852,
  log-loss 0.397 vs 0.576.
- Intervals: Mondrian conformal by (carbon class × training-support bin) fitted on nmrshiftdb2 valid
  leaves gold over-covered (cov90 0.951) — the cause is label noise (literature vs raw), not support.
  Raw-label scale factor by 2-fold cross-fitting on gold: s90 = 0.802 (folds 0.828 / 0.777),
  cross-fitted gold cov90 0.908 (cov50 0.499, cov80 0.799, cov95 0.949). Effect on literature-type
  sealed data checked on the NMRexp-2023 proxy before adopting.
- NMRexp-2023 proxy (3,622 spectra, unseen years, assignment-free; final_v1): MAE 1.226 (novel 1.233);
  cov90 by scale 1.00/0.95/0.90/0.85/0.80 = 0.913/0.905/0.896/0.885/0.873.
- Rule fixed before the sealed run: s* maximises the smallest distance to the band edges
  (0.87, 0.93) over both calibration populations — gold (raw labels, 2-fold cross-fitted, so gold
  coverage is reported with factors it did not influence) and the NMRexp-2023 proxy (literature
  labels, not sealed). Applied once to the final model, then frozen for the sealed evaluation.

## E-009 (2026-11-09) NMRexp unassigned peak lists help measurably → admitted
- Aux data: NMRexp 13C spectra from papers ≤ 2022 (2023 kept unseen as sealed proxy; 2024+ sealed;
  undated excluded), one per (constitution, solvent), unique signal count = carbon environments,
  250,000 spectra (`build_nmrexp_train.py`); loss = sorted-matching L1 between per-environment mean
  predictions and sorted observed shifts, weight 0.5, one aux batch per assigned batch.
- 5-seed ensembles on final_v1 split, 8×384: nsdb test MAE 1.217 (aux) vs 1.307 (no aux).
  Gold (AILSA 101): 0.909 vs 1.020, paired −0.111 [−0.140, −0.083]; worst carbon 3.09 vs 3.47
  (CI excludes 0). 4a: top-1 0.800 vs 0.822, log-loss 0.488 vs 0.537 (n.s.).
- Leak found and fixed: 217 aux spectra belonged to BMRB metabolomics compounds (the BMRB exclusion
  list was created after the aux set) → filtered file `nmrexp_train_le2022_final.jsonl.gz`
  (249,783); final accurate tier retrained on it (Draco array, models/final_aux2).
- Licence: NMRexp CC BY 4.0 (attribution in LICENSES.md).

## E-011 (2026-11-09) Posterior calibrated on independent decoy problems (approach 6) → 4a log-loss significant
- Calibration set (`scripts/build_calib_decoys.py`, ponder `bench/calib_decoys.jsonl`): 200 problems
  from the final_v1 VALID split (never trained on; 7–12 heavy atoms, every carbon assigned), each with
  up to 199 Surge isomers of the same formula and the same multiset of carbon H counts.
- `eval_discrimination.py --calib`: κ, ν, T, ε and evidence normalisation fitted once per predictor on
  the calibration problems, then applied unchanged to the referees (no fitting on test cases).
  final_aux2 chose κ = 4, ν = 10, T = 1, ε = 0, √n normalisation; HOSE κ = 4, ν = 2, T = 1, ε = 0.01, √n.
- 4a (45): final_aux2 top-1 0.822, log-loss 0.344, ECE 0.047; HOSE 0.633 / 0.662 / 0.164.
  Paired: top-1 +0.333 [0.178, 0.489], log-loss −0.318 [−0.505, −0.146] — both exclude 0.
- Decision: this is the scoring protocol for all discrimination referees and is shipped with the
  model (`scoring.json`). Earlier CV-on-test approaches (E-010) are superseded.

## L-001 (2026-11-09) Literature comparison on a Jonas-style split (comparison only, not a criterion)
- `scripts/make_jonas_split.py`: random 80/20 by molecule (salted hash of canonical SMILES), elements
  {H,C,O,N,P,S,F,Cl}, ≤ 64 atoms incl. H, all exclusions applied — Jonas & Kuhn's protocol, NOT their
  identical file. train 20,255 / valid 2,322 / test 5,531 spectra.
- Single model, final recipe (8×384): test MAE 1.227 (assigned nmrshiftdb2 only), 1.149 (+ NMRexp aux).
- Published (own splits): Jonas & Kuhn 1.43; SGNN 1.27 (re-run 1.261); GT-NMR 1.189 / 1.165 (re-run on
  NMRNet standard split); NMRNet++ 0.927 (3D, NMRexp). Different splits → indicative only.

## E-012 (2026-11-09) Speed: the 5-member 8×384 ensemble misses ≤ 10 ms → distil into one student
- `scripts/bench_accurate.py`, 500 structures with 13–32 C, batched, featurisation + support included.
  ponder (Xeon Silver 4114, loaded): 89.2 ms (1 thread), 32.9 (4), 26.1 (8), 23.8 (16).
  Sheldon (Xeon Gold 6230, loaded): 92.6 (1), 25.4 (8). Profile (1 thread): featurisation 1.9 ms,
  support 1.3 ms, one 8×384 network ≈ 23 ms, five ≈ 119 ms.
- Decision: the shipped accurate tier is a single student network distilled from the final_aux2
  ensemble (teacher means on training molecules, 249,783 NMRexp molecules and 100,000 COCONUT
  structures, evaluation structures excluded) plus the true labels and the NMRexp aux loss; sizes
  6×256 and 8×256 trained, the smallest within ≤ 10 ms whose referee results hold is chosen.

## D-010 (2026-11-09) BMRB raw data: phase from the operator's 1r, deposited solvent, DEPT polarity
- Finding: with the operator-phase convention verified on the AILSA/Jena data (D-003) the BMRB
  metabolomics 13C spectra correlate with the operator's own processed spectrum (pdata/1/1r) at
  r ≈ −0.9 (older consoles, DSPFVS 10 with PKNL): lines come out inverted/dispersive and most peaks
  are lost (first pass: 190 of 577 entries qualified, 889 deposited shifts without a raw peak).
- Fix (`process._phase_from_1r`): if 1r exists and our spectrum with the operator's phases correlates
  < 0.98 with it, p0/p1 are fitted to the 1r (both smoothed with a 6 Hz Gaussian, grids aligned by
  magnitude cross-correlation); fitted r = 0.97–0.9999 on the checked entries. Spectra that already
  reproduce their 1r (all AILSA/Jena data checked so far) are unchanged.
- Solvent: the acquisition parameter SOLVENT is a stale console default in many BMRB entries
  ("Aceton" for D2O samples, 75 of 577); the deposited (curated) solvent is tried first, the acqus
  value only if its referencing agrees better with the depositor's scale (smallest |global offset|).
- DEPT-135: sign of the dominant line within ±0.12 ppm; global polarity fixed from the relative
  signs of CH2 versus CH/CH3 when both classes are present (operator phasing is sometimes inverted).
- HSQC: only where the operator's processed 2D (pdata/2rr) exists; DEPT-135 exists for every entry.
  Swaps between carbons of the same multiplicity are not detectable by these checks.

## D-011 (2026-11-10) Final gold set: AILSA + BMRB, nothing any shipped model has seen
- Sources: AILSA/nmrXiv raw data (D-005) and the BMRB metabolomics harvest (1,029 entries with 13C
  assignments and a raw 1D 13C FID; 968 with unique assignments; `gold_bmrb.py`, D-010/D-012
  processing; 942 referenced, 25 without a usable reference). Atom rule as D-005 (raw peak within
  0.20 ppm after one global offset, SNR ≥ 5, no DEPT-135/DEPT-90/HSQC contradiction; ≥ 5 and ≥ 60 %
  of a compound's assigned carbons verified), one entry per constitution.
- Bug found and fixed before any reported evaluation: BMRB `atom_index` refers to the RDKit molecule
  of the entry's structure file (removeHs), not to the SMILES parse. Element + H count are now
  checked for every assigned atom before and after canonical renumbering (0 mismatches over all
  gold carbons, AILSA included).
- Seen-compound rule: the training-time exclusion list `bmrb_all.ik1` was built from the interim
  harvest (604 entries), so many BMRB compounds were not excluded from training. A compound seen in
  ANY training input of the shipped models — assigned nmrshiftdb2 train/valid records (28,861 ik1),
  NMRexp aux spectra (248,049), the distillation corpus (364,377) — is not gold (`bench/seen/*.ik1`).
- Final gold (`assemble_gold.py`): 407 compounds (102 AILSA + 305 BMRB), 4,189 verified carbons;
  348 natural products (InChIKey first block in COCONUT: 63 AILSA + 285 BMRB). Solvents D2O 174,
  CDCl3 121, DMSO 63, CD3OD 26, C6D6 10, acetone 6, pyridine 4, CD3CN 2, THF 1. Rejected: 152
  compounds with a multiplicity contradiction (150 BMRB, 2 AILSA), 4 BMRB with an impossible carbonyl
  shift (open-chain drawings of species that are hemiacetals in D2O: pyridoxal, ribose-5-phosphate,
  two oligosaccharides at 96–101 ppm), 77 BMRB seen in training, 21 duplicate constitutions.
  HOSE and JK19 baselines were trained on the nmrshiftdb2 train split only.

## D-012 (2026-11-10) Gold checks made complete; one IUPAC unified scale for every solvent
- Finding: DEPT-135 alone cannot separate CH from CH3, a small quaternary residue counted as a line,
  and atoms with a contradiction were dropped individually while the rest of the compound stayed.
  First 533-compound assembly: ensemble gold MAE 1.97 ppm, with BMRB entries at 20–47 ppm MAE
  (sinapaldehyde: 126 ppm on the OCH3, 56 ppm on the CHO; digoxigenin: 178 ppm on a CH2).
- Rules now: (1) DEPT-135 and DEPT-90 (present for every BMRB entry) give the full multiplicity; a
  line counts only above 5σ and above 15 % (DEPT-135) / 25 % (DEPT-90) of the median line height at
  the molecule's assigned positions of that class; a line where none is expected is a contradiction
  unless another assigned carbon within ±0.12 ppm explains it. (2) One contradiction rejects the
  compound (a swap or wrong structure always involves more than the carbon detected). (3) Carbonyl
  windows: a C=O carbon below 160 ppm (aldehyde/ketone) or 140 ppm (acid/ester/amide) means the drawn
  constitution is not the measured species. Textbook bounds, not fitted. (4) The deposited solvent
  is used unless it cannot be referenced (acqus SOLVENT is a stale default in 329 BMRB entries).
- Scale: the IUPAC unified scale uses Ξ(13C) = 25.145020 % of the 1H reference line for every
  solvent; for aqueous samples the DSS methyl line is that reference. The previous pipeline used
  Ξ_DSS = 25.144953 % for D2O (biomolecular/BMRB convention), which puts 13C 2.66 ppm higher; the
  grid-searched deposited→raw offset is −2.66 ppm for every DSS-referenced BMRB D2O entry, as
  expected. On the unified scale the ensemble's median signed D2O error is +0.34 ppm (was −2.30).
- Result: gold MAE (404 compounds evaluated) ensemble 1.250, HOSE 2.448; the remaining gross errors
  are gone (RMSE 2.81 vs 5.75).

## E-013 (2026-11-10) Shipped accurate tier: distilled student 6×256
- Students (`train.py --distill`, teacher final_aux2 means on 366,564 molecules, weight 1.0, + true
  labels + NMRexp aux, 40 epochs, A100 ~37 min): nsdb test MAE 6×256 1.315, 8×256 1.276 (ensemble
  1.214).
- Gold (407-compound set, 404 evaluated, 4,150 carbons): MAE 6×256 1.366, 8×256 1.344, ensemble
  1.250, HOSE 2.448. 6×256 − HOSE: −1.082 [−1.203, −0.968]; 6×256 − 8×256: +0.022 [0.000, 0.043].
- Speed (`bench_accurate.py`, 1,000 COCONUT structures with 13–32 C, batched, featurisation and
  support included, idle ponder Xeon Silver 4114 2.2 GHz): 6×256 8.29 / 5.79 / 4.47 / 3.66 ms at
  1/2/4/8 threads; 8×256 10.40 / 7.01 / 5.02 / 4.03 ms.
- Decision (rule of E-012: smallest within ≤ 10 ms whose referee results hold): 6×256, the only
  candidate within 10 ms on a single core; 0.022 ppm behind 8×256 on gold. Referee results are
  checked in the final evaluation (criteria 4, 6); if they do not hold, 8×256 is next.

## E-014 (2026-11-10) Sealed holdout (criterion 5) and coverage (criterion 8)
- Frozen model: student 6×256 with interval scale 0.78 (two-population rule, E-010; folds chose
  0.78 / 0.78, gold cross-fitted cov90 0.912, NMRexp-2023 proxy cov90 0.884). Prediction files were
  hashed and committed (1f685c6) before any sealed label was read: NMRexp 188,491 rows
  (d57d0052…), Jena 40 compounds (ae8ef623…).
- NMRexp, records first published 2024+ (literature peak lists, assignment-free): 169,457 spectra
  scored; MAE 1.125, P95 3.34; cov90 0.883 (novel constitutions 0.883). Retrospective (NMRexp 2023,
  unseen year, same protocol): MAE 1.077 [1.016, 1.138] → sealed within the CI, gap +0.048.
- Jena, papers from 2024 (raw FIDs, assignment-free): 35 processed by the frozen builder, 26 with
  ≥ 5 matched peaks; MAE 1.352 [0.928, 1.945], cov90 0.898. Retrospective (Jena gold-B, 163
  compounds): MAE 1.342 [1.044, 1.677], cov90 0.903 → within, gap +0.010.
- Jena gold-B with the shipped model: MAE 1.342 vs HOSE 2.411, paired −1.068 [−1.207, −0.941].

## E-015 (2026-11-10) Fast tier distilled from the shipped accurate tier (criterion 7)
- `fast_build.py`, teacher student 6×256, corpus 509,743 structures (training molecules, COCONUT,
  Surge isomers of training formulas), every evaluation structure excluded (exclusion lists + all
  96,341 referee candidates incl. decoys and calibration problems): 506,670 used, 12,944,331 entries
  (r = 0..6), 272 MB.
- Pruning (`fast_prune.py`; count ≥ 2 for r ≥ 1 → B 4.1 M entries 86 MB; additionally count ≥ 5
  for r ≥ 3 → C 1.37 M entries 29 MB). 4b (176 cases, posterior calibrated on the independent
  decoys): top-1 0.972 for all three; log-loss 0.160 / 0.142 / 0.192. Shipped: C (same top-1,
  one tenth of the size and memory).
- Speed (`bench_fast.py`, 500 COCONUT structures with 13–32 C, one core, table C): vitus i9-9880H
  0.75–0.86 ms, ponder Xeon Silver 4114 (loaded, pinned core) 0.94 ms per structure.
- Incremental: bug found — atoms whose labelled neighbour list changed through an aromaticity change
  away from the edit kept stale keys (1/428 mismatches). Fixed (re-seed on neighbour-list change),
  regression test on fused aromatic systems (fails on the old code: biphenyl). After the fix
  raise-order 443/443, lower-order 488/488, rewire 500/500 equal to full prediction.
- Gold set (4,150 carbons): fast MAE 1.957 (C) / 1.887 (B) / 1.813 (full) vs accurate 1.366 and
  HOSE 2.448. By matched radius (C): r 1: 6.1 ppm (88 atoms), r 2: 3.3 (823), r 3: 2.0 (895),
  r 4: 1.6 (684), r 5: 1.25 (503), r 6: 1.18 (1,156). Exact-key backoff is coarse when an
  environment is rare (ethanol: 13.0 / 38.9 ppm at r 1 / r 0, accurate tier 18.6 / 58.7); these
  carbons are flagged `low support`.
- Byte identity (`fast_determinism.py`, 2,000 explicit Kekulé graphs): output sha256 identical in
  repeated runs and across Linux (Python 3.12.16, RDKit 2026.09.2, numpy 2.5) and macOS (3.12.14,
  RDKit 2025.09.3, numpy 1.26): table C e6161…, table B 730d2….

## E-016 (2026-11-10) Final referees for the shipped accurate tier (criteria 4 and 6)
All with the posterior calibrated once per predictor on the 200 independent decoy problems (E-011).
- Gold (404 compounds evaluated, 4,150 carbons): 6×256 MAE 1.366, P95 4.62, worst carbon 4.14.
  vs HOSE: MAE −1.082 [−1.203, −0.968], P95 −4.04, worst −3.75 (all CIs exclude 0).
  vs JK19 (paired on its 382 parsable compounds): MAE −0.327 [−0.368, −0.285], P95 −0.90,
  worst −0.73 (all exclude 0). vs today's AILSA tables without self-hits (99 AILSA compounds):
  MAE −0.462 [−0.596, −0.341].
- 4a (45 revisions): 6×256 top-1 0.800, log-loss 0.356, ECE 0.045; HOSE 0.633 / 0.662; JK19
  0.789 / 0.406. vs HOSE: top-1 +0.311 [0.178, 0.467], log-loss −0.306 [−0.494, −0.125].
  vs JK19: top-1 +0.156 [0.044, 0.289], log-loss −0.049 [−0.200, +0.078] (NOT significant).
- 4b (176: 142 AILSA LSD sets, 28 Surge, 6 faulon-ng): 6×256 top-1 0.955, log-loss 0.153, ECE
  0.040; HOSE 0.864 / 0.851; AILSA tables 0.898 / 1.155; JK19 0.932 / 0.270. vs HOSE: +0.091
  [0.045, 0.142], −0.698 [−0.841, −0.562]; vs AILSA tables: +0.057 [0.011, 0.102], −1.003
  [−1.185, −0.836]; vs JK19: top-1 +0.023 [−0.017, +0.062] (NOT significant), log-loss −0.117
  [−0.169, −0.064].
- Pooled 4a+4b (221): vs JK19 top-1 +0.050 [0.013, 0.090], log-loss −0.103 [−0.155, −0.054];
  vs HOSE +0.136 [0.086, 0.186], −0.618 [−0.735, −0.505].
- Reading of criterion 6: `freeze_metrics.py` (written before these results) requires every
  referee separately AND pooled. Under that reading two of the four per-referee comparisons with
  JK19 are not significant (point estimates favour 6×256 in all four). The bar is not lowered;
  approaches to settle it: (1) more 4b cases from a source planned before (Surge isomers with
  measured multiplicities for BMRB gold compounds, ≤ 14 heavy atoms, every carbon verified on raw
  data: 124 source compounds); (2) more 4a cases (additional literature revisions, same protocol,
  compounds seen in training removed); all old and new numbers are reported.
- Ensemble teacher for reference: 4a 0.822 / 0.344, 4b 0.955 / 0.139 — the student loses nothing
  in top-1 and 0.013 in log-loss.

## E-017 (2026-11-10) 4b extended with Surge decoys for BMRB gold compounds (approach 1 for E-016)
- Sources: BMRB gold compounds with ≤ 14 heavy atoms and every carbon verified on raw data (124);
  Surge isomers with the measured multiplicities, ≤ 999 decoys per case, 600 s cap (47 truncated):
  117 cases, 94,784 candidates (`surge_sources_from_gold.py`, `build_4b_surge.py --procs 24`).
  117 of these decoys (0.1 %) occur in the fast-tier corpus; the truths were excluded from it.
- BMRB-Surge alone (117): 6×256 top-1 0.957 / log-loss 0.099; JK19 0.974 / 0.084; HOSE
  0.949 / 0.216; fast tier 0.906 / 0.203. On these small metabolites (mostly D2O) JK19 is slightly
  better than the shipped model.
- All 4b (293 = 142 AILSA LSD + 28 AILSA-Surge + 117 BMRB-Surge + 6 faulon-ng), merged per case
  (`merge_referee_runs.py`): 6×256 0.956 / 0.131; JK19 0.949 / 0.196; HOSE 0.898 / 0.597;
  fast 0.945 / 0.196. Paired: vs JK19 top-1 +0.007 [−0.024, 0.038] (n.s.), log-loss −0.065
  [−0.108, −0.021]; vs HOSE +0.058 [0.020, 0.096], −0.466 [−0.564, −0.375]; fast vs accurate
  top-1 −1.0 points.
- Conclusion for top-1 vs JK19 on 4b: both near 95 %, 20 discordant cases (11 : 9). Approaches so
  far: original 176 cases (+0.023 [−0.017, 0.062]); +117 BMRB-Surge cases (+0.007 [−0.024,
  0.038]); other accurate-tier variants (ensemble teacher +0.023 on the 176, 8×256 worse). At a
  6.8 % discordance rate a true difference of +0.007 needs about 5,300 cases for the expected CI
  to exclude zero and about 10,900 for 80 % power. Not shown; gap quantified above.

## D-013 (2026-11-10) Gold atoms must carry a unified-scale value (criterion 2) → final gold 401
- Trial freeze found 72 gold atoms (6 AILSA compounds, CDCl3/DMSO) without a unified-scale value:
  the 1H residual line was not found, only the 13C solvent line. Criterion 2 asks for the IUPAC
  unified scale, so such atoms are no longer gold (`assemble_gold.py`; 79 atoms dropped).
- Final gold: 401 compounds (96 AILSA + 305 BMRB), 4,117 carbons, 343 natural products (58 AILSA +
  285 BMRB in COCONUT); D2O 174, CDCl3 117, DMSO 61, CD3OD 26, C6D6 10, acetone 6, pyridine 4,
  CD3CN 2, THF 1. Evaluated on the solvent scale (the training-data convention, D-004): 398
  compounds / 4,078 carbons (3 compounds lack a 13C solvent-line value).
- Shipped 6×256 on it: MAE 1.372, P95 4.63, worst carbon 4.16; vs HOSE −1.075 [−1.190, −0.962];
  vs JK19 −0.320 [−0.362, −0.278] (376 compounds JK19 can parse); vs today's AILSA tables
  (93 AILSA compounds, self-hits removed) −0.465 [−0.607, −0.338]. Ensemble teacher 1.254.
- Error budget: 1.372 = noise 0.029 + referencing 0.133 + unseen environments 0.234 +
  stereo/conformation 0.087 + model 0.889; MAE by HOSE match radius 1..5: 2.88 / 2.03 / 1.34 /
  1.07 / 0.76.
- Intervals (frozen factor 0.78, unchanged): gold cov90 with the shipped intervals 0.911;
  cross-fitted on the 401 set 0.914 (folds would choose 0.78 / 0.80).
- Rows of E-013/E-016 quoting gold numbers refer to the 407-compound assembly; the final numbers
  are these.

## E-018 (2026-11-10) Tie credit bug fixed; corrected referees; top-1 vs JK19 not achievable here
- Bug: `discrimination_metrics` gave ties at the maximum fair fractional credit in the aggregate
  top-1 but wrote the per-case values truncated to integers (0.5 → 0). All paired top-1 CIs
  (eval_discrimination, freeze, merge) used the per-case values, so predictors that tie were
  penalised there — above all stereo-blind ones (HOSE, JK19) on the 26 stereo-only revisions.
  Fixed (`per_case_top1` fractional, regression test); every referee run repeated. 4b results are
  unchanged (no ties); 4a paired top-1 numbers in E-011, E-016 and E-017 are superseded by these.
- 4a, 82 revisions (45 original + 37 additional literature cases, `build_4a_extra.py`; 17 further
  candidates dropped because a structure occurs in a training input): 6×256 top-1 0.805, log-loss
  0.330; ensemble 0.817 / 0.322; JK19 0.829 / 0.344; HOSE 0.683 / 0.583.
  vs HOSE: +0.122 [0.018, 0.232], −0.253 [−0.373, −0.140]. vs JK19: −0.024 [−0.104, 0.061],
  −0.014 [−0.108, 0.068] (both n.s.). 45 original cases alone vs JK19: +0.011 top-1.
- 4b, 293: unchanged from E-017 (vs JK19 top-1 +0.007 [−0.024, 0.038] n.s., log-loss −0.065
  [−0.108, −0.021]; vs HOSE and AILSA tables both significant).
- Pooled 4a+4b (375): vs JK19 top-1 0.000 [−0.029, 0.029], log-loss −0.054 [−0.095, −0.016];
  vs HOSE +0.072 [0.033, 0.109], −0.419 [−0.502, −0.340]. Ensemble teacher vs JK19 (258 cases
  with all three): top-1 +0.012 [−0.023, 0.047], log-loss −0.096 [−0.158, −0.030].
- Criterion 6, discrimination part against JK19: NOT met for top-1 (4a, 4b, pooled) nor for 4a
  log-loss; met for 4b and pooled log-loss. Approaches: (1) original referees (45 / 176 cases);
  (2) 4b extended by 117 BMRB-Surge cases; (3) 4a extended by 37 literature revisions; (4) larger
  accurate model (5 × 8×384 ensemble) — none separates top-1 from JK19. Gap: top-1 difference
  0.000 [−0.029, 0.029] pooled; at the observed discordance (12 + 15 of 82 on 4a, 11 + 9 of 293 on
  4b) the point estimates are within ±0.025 of zero. Shift accuracy against JK19 is clearly better
  (gold MAE −0.320 [−0.362, −0.278], P95 −0.85, worst carbon −0.71); the two models rank
  candidate structures equally well, ours with better-calibrated probabilities.

## E-019 (2026-11-10, written before the result) Approach 5 for criterion 6: offset-robust scoring option
- Rationale: literature 13C lists carry constant referencing offsets (D-004: up to 1.4 ppm between
  conventions; uniflorine A in 4a ~2.1 ppm); DP4 removes systematic offsets per candidate (linear
  scaling). Our posterior does not.
- Protocol: candidate-wise offset o = median(exp − pred), clipped to ±3 ppm, subtracted before
  the Student-t evidence, added as a calibration option (GRID_OFFSET = no/yes) next to κ, ν, T, ε
  and normalisation. Selection solely on the 200 independent calibration problems with the
  existing objective (calibration log-loss), separately per predictor, identical for every
  predictor (6×256, ensemble, HOSE, AILSA tables, JK19, fast tier). Whatever the calibration picks
  is the protocol; all referees are re-run; both protocols' results are reported.
- Result (E-019): the calibration problems chose offset removal for HOSE and for the ensemble
  teacher, not for the shipped 6×256, JK19, the fast tier or the AILSA tables. Protocol as
  pre-declared → these runs are the official referee results (`artefacts/eval/final_s6x256_off`).
  6×256 and JK19 are unchanged: 4a (82) vs JK19 top-1 −0.024 [−0.110, 0.055], log-loss −0.014
  [−0.109, 0.067]; 4b (293) vs JK19 +0.007 [−0.024, 0.038], −0.065 [−0.108, −0.023]. vs HOSE
  (now with offset): 4a +0.122 [0.012, 0.232], −0.282 [−0.419, −0.152]; 4b +0.065 [0.027, 0.102],
  −0.523 [−0.635, −0.423]. vs AILSA tables (176): +0.057 [0.011, 0.108], −1.003 [−1.182, −0.833].

## E-020 (2026-11-10) Criterion 6, discrimination against JK19: not achievable with these referees
Five distinct approaches (E-016 original referees; E-017 +117 BMRB-Surge cases; E-018 +37 literature
revisions; E-018 larger accurate model = 5 × 8×384 ensemble; E-019 calibration-selected
offset-robust scoring) leave top-1 against JK19 at 4a −0.024 [−0.110, 0.055], 4b +0.007
[−0.024, 0.038], pooled 0.000 [−0.029, 0.029], and 4a log-loss at −0.014 [−0.109, 0.067].
Where the referees can separate the models they favour 6×256 (4b log-loss −0.065 [−0.108,
−0.023]; gold MAE −0.320, P95 −0.85, worst carbon −0.71, all significant). The constitutional
revisions are decided by 7 discordant cases (3 : 4) and the stereo-only revisions are at chance for
every model (CIP features carry no diastereomer skill, E-008). Status in the report: NOT MET,
shown infeasible here; every other part of criterion 6 (HOSE on gold/4a/4b, JK19 on gold, ≤ 10 ms,
no 3D, not worse than AILSA tables, sealed within the retrospective CI) is met.

## E-021 (2026-11-10) DFT arbitration of disputed and random training records (criterion 3)
- Sent 83 nmrshiftdb2 training records: 15 each flagged offset / swap / wrong structure / outlier by
  the screen (S-001; the swap list was cut to 8 runnable records) and 30 random unflagged records.
  Protocol (qm-nmr-calc building blocks): CREST 3.0.2/GFN2-xTB ALPB conformers, ≤ 8 to DFT,
  B3LYP/6-31G* COSMO optimisation, GIAO B3LYP/6-311+G(2d,p) COSMO, Boltzmann averaging, DELTA50
  v2.0 linear scaling; verdict rules fixed before the runs (offset: DFT reproduces ≥ 0.7 ppm of the
  flagged offset with the same sign; swap: swapped assignment better by ≥ 2 ppm; wrong structure:
  offset-free MAE exp–DFT ≥ 3 ppm; random: data wrong if offset-free MAE ≥ 3 ppm).
- State at the report (summary 2026-11-10 18:33 UTC): 60 completed, 6 failed (no conformer passed
  the topology/stereo check; < 50 % of DFT optimisations converged; a strained structure could not
  be embedded), 17 still queued (another project's multi-day jobs fill the 10-node user quota).
- Disputed (35 completed): data wrong 25 (0.714 [0.549, 0.837]), model wrong 5, undecided 5. By
  flag: offset 7/2/3, swap 3/0/0, wrong structure 8/0/0, outlier 7/3/2 (data/model/undecided).
- Random unflagged (25 completed): data wrong 5 (0.20 [0.09, 0.39]), data ok 20.
- Caveat: DFT at this level is itself a coarse referee — on the random sample its median MAE
  against experiment is 2.56 ppm, the shipped model's 1.04 ppm — so "data wrong" on the random
  sample (MAE ≥ 3 ppm) mixes real record errors with DFT failures. For flagged records the screen
  was mostly right: in 25 of 35 the data, not the model, were wrong.
- Update 2026-11-11 08:29 UTC: 62 completed, 7 failed, 14 still queued. Disputed (36): data wrong
  26 (0.722 [0.560, 0.842]), model wrong 5, undecided 5. Random (26): data wrong 5 (0.19
  [0.09, 0.38]). DFT vs experiment on the random sample: median MAE 2.58 ppm (model 1.06).
- Final 2026-11-18 (all 83 finished on 2026-11-17; summary collected 15:05 UTC): 74 completed,
  9 failed (the two new failures: CREST conformer search aborted twice with exit code 2).
  Disputed (46): data wrong 34 (0.739 [0.597, 0.844]), model wrong 7, undecided 5. By flag
  (data/model/undecided/failed): offset 9/2/3/1, swap 3/0/0/5, wrong structure 15/0/0/0,
  outlier 7/5/2/1. Random unflagged (28): data wrong 5 (0.179 [0.079, 0.356]), data ok 23,
  failed 2. DFT vs experiment on the random sample: median MAE 2.553 ppm (model 1.062). The
  conclusion stands: for flagged records the screen was mostly right (34 of 46 data wrong); the
  random-sample "data wrong" rate still mixes record errors with DFT failures.

## E-022 (2026-11-12) Fast tier v2: ring size in the environment keys
- Finding (asked whether the Weisfeiler-Lehman keys are canonical): they are invariant to atom
  order, but WL refinement only sees the tree of walks from an atom, not where walks meet again,
  so it cannot see ring sizes. All cycloalkane CH2 shared one key at every radius; the fast tier
  predicted 27.2 ppm for cyclopropane (lit. −2.8) through cycloheptane (28.7), with status "ok".
  The accurate tier has ring-size features and was right (−1.0 / 22.3 / 26.2 / 27.1 / 28.7).
- Change: the smallest ring size through each atom (3..7, 8 = larger) enters the atom invariant
  (`_smallest_rings`, breadth-first search over ring bonds). The accurate tier's training-support
  table uses the same keys; to keep the frozen accurate tier, its intervals and the sealed-run
  evidence unchanged, the key definition is bound to the table format: SPFT1 (support table, no
  ring size) and SPFT2 (new fast table). Accurate-tier outputs for 1,000 molecules are
  bit-identical to the frozen package (shift, sigma, status, support).
- Rebuilt table (same corpus and teacher; exclusions now also cover the 117 BMRB-Surge sets and the
  37 extra revisions): 13,619,963 entries, pruned to 1,487,313 (31 MB). Gold (398 compounds,
  4,078 carbons): MAE 1.910 (v1 1.964); cyclopropane −1.24, cyclobutane 22.47, cyclopentane 26.28,
  cycloheptane 28.63. 4b (293): top-1 0.952 (v1 0.945), log-loss 0.161 (v1 0.196); accurate 0.956
  / 0.131 → gap 0.3 points. Calibration refitted (κ 4, ν 2, T 1, sum, no offset).
- Speed (vitus, one core, paired with the v1 algorithm): 0.79–0.90 ms vs 0.77–0.87 ms; ring search
  0.036 ms per molecule. Byte identity Linux/macOS: output sha256 6e02558f…; incremental equal
  raise 443/443, lower 488/488, rewire 500/500.
- Unchanged limit: rare motifs back off to radius 0–1 (3 % of gold carbons; MAE 13.9 / 5.7 ppm),
  e.g. the quaternary C of 1,1-dimethylcyclopropane (51.9 from the radius-0 bucket that mixes
  cyclopropane and epoxide carbons; accurate tier 11.9). Consumers should treat radius < 2 as a miss.

## E-023 (2026-11-25) Double-bond configuration (E/Z) never reaches the accurate tier
- Found while checking faulon-ng's input path (HeavyGraph.from_rdkit on SDF molecules with explicit
  H): HeavyGraph keeps E/Z (db_stereo) and to_rdkit sets STEREOCIS/STEREOTRANS, but featurize_mol
  calls the legacy AssignStereochemistry(cleanIt=True, force=True), which clears bond stereo that is
  not backed by bond directions. The two E/Z bond-feature slots are therefore always 0. E- and
  Z-crotonic acid, cis- and trans-2-butene get identical predictions. Tetrahedral stereo is fine:
  R/S labels reach the features (menthol vs neomenthol differ), also for SDF input with explicit H
  (round trip identical to the SMILES path for alanine, menthol, glucose, cholesterol).
- Training (scripts/train.py) uses the same from_rdkit → to_rdkit → featurize_mol path, so the
  shipped models never saw E/Z either: training and inference are consistent and every reported
  number stands.
- Size of the effect (shipped student, gold set): 32 of 401 compounds have a stereo-defined double
  bond; 117 of 4,078 carbons sit on or next to one: MAE 1.669 (E, n = 104) and 1.791 (Z, n = 13,
  mean signed error +0.92 ppm, i.e. Z carbons predicted E-like) vs 1.363 elsewhere. Upper bound of
  the gain on the gold MAE: < 0.01 ppm. None of the 20 stereo revisions in 4a is an E/Z-only case;
  constitution ranking (AILSA, faulon-ng, Surge) is unaffected because candidates carry no E/Z.
- Decision: documented as a known limitation (model card, featurize docstring); fixing it means
  changing the features and retraining teacher, student and fast table (a new major version), which
  is left to Christoph.
