#!/usr/bin/env python3
"""Training-support table for the accurate tier: how often does a carbon's environment occur in the
training data? Fast-tier integer keys (radius 0..R) of every carbon of every training-split molecule
are counted; the table is saved in the fast-table format (shift/sigma fields unused, count used).
At prediction time support(atom) = largest r whose key occurs >= 2 times; it drives the support
flag (status 'low support' for r <= 2) and the Mondrian conformal bins.

  build_support.py RECORDS.jsonl.gz SPLITS.tsv OUT.spft [RMAX=6]
"""
import gzip
import json
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rdkit import Chem, RDLogger  # noqa: E402

from shiftpred.fast import FastTable, perceive, wl_keys  # noqa: E402
from shiftpred.graph import HeavyGraph  # noqa: E402

RDLogger.DisableLog("rdApp.*")


def main(records, splits, out, rmax=6):
    sp = {}
    for line in open(splits):
        f = line.rstrip("\n").split("\t")
        if f[0] != "rec_id":
            sp[f[0]] = f[3]
    seen, cnt = set(), Counter()
    for line in gzip.open(records, "rt"):
        r = json.loads(line)
        if sp.get(r["rec_id"]) != "train" or r["smiles"] in seen:
            continue
        seen.add(r["smiles"])
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None:
            continue
        inv, nbrs, st, is_c = perceive(HeavyGraph.from_rdkit(m))
        keys = wl_keys(inv, nbrs, rmax)
        for i, c in enumerate(is_c):
            if c:
                for rr in range(rmax + 1):
                    cnt[(rr, keys[rr][i])] += 1
    FastTable({k: (0, 0, v) for k, v in cnt.items()}, rmax).save(out)
    print("molecules", len(seen), "entries", len(cnt))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 6)
