#!/bin/sh
# Copy the LSD input file of every recovered candidate-set iteration (Sheldon; no answer keys).
# usage: copy_ailsa_lsd.sh SUMMARY.tsv ARMS.txt OUTDIR
SUM=$1; ARMS=$2; OUT=$3
tail -n +2 "$SUM" | while IFS="$(printf '\t')" read case it rest; do
  arm=$(awk -v c="$case" '$2==c{print $1}' "$ARMS")
  for a in $arm case-uat-results-opus5-rest case-uat-results-opus5-baseline case-uat-results case-uat-results-opus5-paired; do
    f=/mnt/raid_drive/chris/$a/$case/analysis/$it/compound.lsd
    if [ -f "$f" ]; then
      mkdir -p "$OUT/$case"; cp "$f" "$OUT/$case/$(echo "$it" | sed 's#/#__#g').lsd"; break
    fi
  done
done
