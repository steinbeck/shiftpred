# Licence and attribution manifest

## Code
All code in this repository: MIT licence (see `LICENSE`). `scripts/ailsa_candidate_sets.py` is copied
from Christoph Steinbeck's AILSA tooling (MIT). Third-party runtime dependencies: numpy (BSD),
RDKit (BSD-3), PyTorch (BSD-3, accurate tier only), nmrglue (BSD-3, gold-set processing only).
`hosegen` (HOSE baseline, evaluation only) is not a dependency of the package.

## Data used to train the shipped models
| Source | What is used | Licence / terms | How we comply |
|---|---|---|---|
| nmrshiftdb2 (dump of 2026-03-15, sourceforge) | measured, atom-assigned 13C spectra only; spectra with a `Program`/`NMRProgram` entry (calculated by commercial predictors, HOSE, CSEARCH or DFT) are excluded | nmrshiftdb2 open content licence (ODbL-style; software built on it must be open source; attribution) | package is open source; every training record carries `source`, record id (`nsdb:<molecule id>:<spectrum index>`, DOI 10.18716/nmrshiftdb2/<molecule id>) and licence string; attribution in model card |
| NMRexp (Zenodo 17296666) | unassigned 13C peak lists from SI files of papers published ≤ 2022 (249,783 spectra), used only through an assignment-free sorted-matching loss (E-009) | CC BY 4.0 | attribution here and in the model card; record id `nmrexp:<row>` of the parquet (sha256 f438d005…) |

| COCONUT structures (natural-product structure collection) | structures only, no shift values: 100,000 structures as unlabelled inputs of the distillation corpus (teacher predictions, E-012) and of the fast-tier corpus (E-015) | COCONUT 2.0 data CC0 | no COCONUT shift values (CNMR_SHIFTS, commercial predictions) are read; evaluation structures excluded |
| Surge isomers of training formulas | generated structures (no data licence) as unlabelled fast-tier corpus | Surge: Apache 2.0 (tool) | generated locally |

The shipped models contain no training records: the accurate tier is network weights plus an
environment-support table of hashed keys (counts only); the fast tier is a table of hashed
environment keys with distilled shift, sigma and count. Neither contains structures or spectra.

Further sources are listed here only once an experiment recorded in DECISIONS.md admitted them.
Evaluated and not admitted: NP-MRD literature assignments (E-005b/E-006, no measurable gain).
Per-record provenance is stored in the private training tables (`rec_id`, `source`, `licence`, `doi`).

## Data used only for testing (never for training, never redistributed)
| Source | Use | Terms |
|---|---|---|
| Jena NMR facility raw data | gold set / sealed holdout (private test use) | cleared by Christoph Steinbeck 2026-11-09 for private testing only |
| AILSA benchmark datasets (nmrXiv raw data) | gold set, discrimination referee 4b | per nmrXiv dataset licences; private use |
| BMRB metabolomics entries | gold set | BMRB terms (free use with attribution) |
| Structure revisions (open literature) | discrimination referee 4a | shift values transcribed for private evaluation; sources cited in the private file |
| NMRexp (Zenodo 17296666) | sealed holdout (papers 2024+), retrospective proxy (papers 2023) | CC BY 4.0 |
| COCONUT / AILSA HOSE tables (lucy-ng-derep.db) | internal comparison only (values are predictions of a commercial program) | never used for training or distillation |
