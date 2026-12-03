#!/bin/sh
# Copy the shipped models into the package (src/shiftpred/models/), run on ponder, then commit.
# usage: package_models.sh ACCURATE_DIR FAST_TABLE.spft SCORING.json
#   ACCURATE_DIR: model.pt, config.json, class_sigma.json, conformal.json (with final scale), support.spft
#   SCORING.json: posterior parameters fitted on the calibration decoys (kappa, nu, T, eps, norm, class_sigma)
# Only model weights and aggregate tables are copied: no training records, no benchmark material.
set -e
A=$1; F=$2; S=$3
D=$(cd "$(dirname "$0")/.." && pwd)/src/shiftpred/models
rm -rf "${D:?}/accurate" "${D:?}/fast"
mkdir -p "$D/accurate" "$D/fast"
for f in model.pt config.json class_sigma.json conformal.json support.spft; do
  cp "$A/$f" "$D/accurate/$f"
done
cp "$S" "$D/accurate/scoring.json"
cp "$F" "$D/fast/table.spft"
( cd "$D" && find . -type f | sort | xargs shasum -a 256 ) > "$D/SHA256SUMS"
cat "$D/SHA256SUMS"
du -sh "$D"
