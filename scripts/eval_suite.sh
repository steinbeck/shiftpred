#!/bin/sh
# Evaluate one or more model dirs on gold (atom-level), 4a and the available 4b sets (ponder).
# usage: eval_suite.sh OUTNAME RECORDS MODEL_DIR [MODEL_DIR ...]
set -e
P=$HOME/shiftprediction-private; PY="$HOME/miniforge3/envs/shiftpred/bin/python -I"
OUT=$1; REC=$2; shift 2
cd $HOME/shiftprediction
M=""; for d in "$@"; do
  [ -f $d/class_sigma.json ] || $PY scripts/class_sigma.py $d $REC > /dev/null
  [ -f $d/conformal.json ] || $PY scripts/calibrate.py $d $REC > /dev/null
  M="$M --mpnn $d"; done
mkdir -p $P/artefacts/eval/$OUT
$PY scripts/eval_gold.py --gold $P/bench/gold/gold_atoms.tsv $M --hose $P/artefacts/models/hose_dev0 --out $P/artefacts/eval/$OUT/gold > $P/artefacts/eval/$OUT/gold.log 2>&1
NPROC=8 $PY scripts/eval_discrimination.py --cases $P/bench/4a/revision_cases.jsonl $M --out $P/artefacts/eval/$OUT/4a > $P/artefacts/eval/$OUT/4a.log 2>&1
NPROC=8 $PY scripts/eval_discrimination.py --cases $P/bench/4b/ailsa_cases_partial37.jsonl $M --solvent-map $P/bench/ailsa/solvent.tsv --out $P/artefacts/eval/$OUT/4b > $P/artefacts/eval/$OUT/4b.log 2>&1
grep -E "^mpnn|^hose" $P/artefacts/eval/$OUT/gold.log | cut -c1-200; grep -E "^mpnn" $P/artefacts/eval/$OUT/4a.log | cut -c1-160; grep -E "^mpnn" $P/artefacts/eval/$OUT/4b.log | cut -c1-160
