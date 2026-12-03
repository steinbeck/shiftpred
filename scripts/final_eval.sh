#!/bin/sh
# Final evaluation of one accurate-tier model directory on ponder (criteria 2, 4, 6, 8 inputs).
#
# usage: final_eval.sh MODEL_DIR OUTNAME [OTHER_DIR[,OTHER_DIR...]]
#   MODEL_DIR   shipped candidate (student), needs model.pt/config.json (+ preds_valid.tsv)
#   OUTNAME     artefacts/eval/OUTNAME/...
#   OTHER_DIR  optional further models scored alongside (other student, the ensemble), reference only
# Steps: support/class sigma/conformal (validation split only) -> NMRexp-2023 coverage sweep
# (literature proxy, not sealed) -> gold (AILSA + BMRB) incl. HOSE, AILSA tables, JK19 file ->
# two-population interval scale (cross-fitted on gold) written into conformal.json -> gold again
# with the final scale -> 4a and 4b with the posterior calibrated on independent decoys.
set -e
P=$HOME/shiftprediction-private
PY="$HOME/miniforge3/envs/shiftpred/bin/python -I"
M=$1; NAME=$2; T=${3:-}
OUT=$P/artefacts/eval/$NAME
REC=$P/data/nsdb_records.jsonl.gz
HOSE=$P/artefacts/models/hose_final_v1
AIL=$P/raw/ailsa_db/lucy-ng-derep.db
JK=$P/artefacts/jk19
cd $HOME/shiftprediction
mkdir -p $OUT
[ -f $M/support.spft ] || cp $P/artefacts/models/final_v1/ens/support.spft $M/
[ -f $M/class_sigma.json ] || $PY scripts/class_sigma.py $M $REC > $OUT/class_sigma.log 2>&1
[ -f $M/conformal.json ] || $PY scripts/calibrate.py $M $REC > $OUT/calibrate.log 2>&1
MP="--mpnn $M"; for t in $(echo "$T" | tr , ' '); do MP="$MP --mpnn $t"; done
JKG=""; [ -f $JK/gold.jsonl ] && JKG="--pred-file jk19::$JK/gold.jsonl"
echo "[$(date +%H:%M)] nmrexp-2023 sweep"
$PY scripts/eval_nmrexp.py --model $M --out $OUT/nmrexp_retro2023 --years 2023-2023 --sample 4000 \
  --train-ik1 $P/data/splits/nsdb_final_v1_train.ik1 \
  --scales 1.0,0.95,0.92,0.9,0.88,0.85,0.82,0.8,0.78,0.75,0.72,0.7 > $OUT/nmrexp.log 2>&1
$PY - $OUT/nmrexp_retro2023/metrics.json $OUT/lit_curve.json <<'EOF'
import json, sys
d = json.load(open(sys.argv[1]))
json.dump({"coverage90_by_scale": d["coverage90_by_scale"]}, open(sys.argv[2], "w"), indent=1)
EOF
echo "[$(date +%H:%M)] interval scale (two-population rule, cross-fitted on gold)"
$PY scripts/cross_conformal_gold.py $M $P/bench/gold/gold_atoms.tsv $OUT/cross_conformal.json \
  --lit-curve $OUT/lit_curve.json --write-scale > $OUT/cross_conformal.log 2>&1
echo "[$(date +%H:%M)] gold"
$PY scripts/eval_gold.py --gold $P/bench/gold/gold_atoms.tsv $MP --hose $HOSE --ailsa $AIL $JKG \
  --out $OUT/gold > $OUT/gold.log 2>&1
CAL="--calib $P/bench/calib_decoys.jsonl"
JK4A=""; [ -f $JK/4a.jsonl ] && JK4A="--pred-file jk19::$JK/4a.jsonl::$P/artefacts/models/jk19_final/class_sigma.json"
echo "[$(date +%H:%M)] 4a"
NPROC=${NPROC:-10} $PY scripts/eval_discrimination.py --cases $P/bench/4a/revision_cases.jsonl $MP --hose $HOSE \
  $JK4A $CAL --out $OUT/4a > $OUT/4a.log 2>&1
# 4b needs the JK19 candidate predictions: wait for them (they come from a GPU job on Draco)
while [ -n "${WAIT_JK4B:-}" ] && [ ! -f $JK/4b.jsonl ]; do sleep 60; done
JK4B=""; [ -f $JK/4b.jsonl ] && JK4B="--pred-file jk19::$JK/4b.jsonl::$P/artefacts/models/jk19_final/class_sigma.json"
echo "[$(date +%H:%M)] 4b"
NPROC=${NPROC:-10} $PY scripts/eval_discrimination.py --cases $P/bench/4b/ailsa_cases.jsonl \
  --cases $P/bench/4b/faulon_cases.jsonl --cases $P/bench/4b/surge_cases.jsonl $MP --hose $HOSE \
  --ailsa $AIL::$HOSE/class_sigma.json $JK4B --solvent-map $P/bench/ailsa/solvent.tsv $CAL \
  --out $OUT/4b > $OUT/4b.log 2>&1
echo "[$(date +%H:%M)] done"
grep -E "^mpnn|^hose|^ailsa|^file" $OUT/gold.log | cut -c1-220
grep -E "^mpnn|^hose|^ailsa|^file" $OUT/4a.log $OUT/4b.log | cut -c1-200
