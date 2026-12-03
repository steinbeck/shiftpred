#!/usr/bin/env python3
"""Source cases for Surge decoys from gold compounds whose every carbon is verified on raw data.

Peaks = (raw shift on the solvent scale, H count) for all carbons (equivalent carbons repeated), so
the multiplicity filter of build_4b_surge.py uses measured multiplicities. ponder.
  surge_sources_from_gold.py GOLD_ATOMS.tsv OUT.jsonl [--sources bmrb] [--max-heavy 14]
"""
import collections
import csv
import json
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def main():
    gold, out = sys.argv[1], sys.argv[2]
    srcs = set(sys.argv[sys.argv.index("--sources") + 1].split(",")) if "--sources" in sys.argv else {"bmrb"}
    maxh = int(sys.argv[sys.argv.index("--max-heavy") + 1]) if "--max-heavy" in sys.argv else 14
    by = collections.defaultdict(list)
    for r in csv.DictReader(open(gold), delimiter="\t"):
        by[r["gold_id"]].append(r)
    n = collections.Counter()
    with open(out, "w") as fh:
        for g, rr in sorted(by.items()):
            if rr[0]["source"] not in srcs:
                continue
            m = Chem.MolFromSmiles(rr[0]["smiles"])
            carbons = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "C"]
            if m.GetNumAtoms() > maxh:
                n["too_large"] += 1
                continue
            got = {int(r["atom"]): r for r in rr if r["shift_solvent"]}
            if set(got) != set(carbons):
                n["not_all_carbons_verified"] += 1
                continue
            peaks = [[float(got[i]["shift_solvent"]), int(got[i]["n_h"])] for i in carbons]
            fh.write(json.dumps({"case": g, "candidates": [Chem.MolToSmiles(m)], "truth_index": 0, "peaks": peaks,
                                 "solvent": rr[0]["solvent"], "origin": rr[0]["source"]}) + "\n")
            n["written"] += 1
    print(dict(n))


if __name__ == "__main__":
    main()
