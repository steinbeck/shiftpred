#!/usr/bin/env python3
"""InChIKey first blocks of every candidate (truths and decoys) in discrimination case files.

The fast tier (and any other distilled table) must never be built on these structures.
  eval_candidates_ik1.py OUT.ik1 cases1.jsonl [cases2.jsonl ...]
"""
import json
import sys
from multiprocessing import Pool

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def ik1(s):
    m = Chem.MolFromSmiles(s)
    if m is None:
        return None
    try:
        return Chem.MolToInchiKey(m).split("-")[0]
    except Exception:  # noqa: BLE001
        return None


def main():
    smis = set()
    for f in sys.argv[2:]:
        for line in open(f):
            smis.update(json.loads(line)["candidates"])
    with Pool(16) as pool:
        keys = {k for k in pool.map(ik1, sorted(smis), chunksize=200) if k}
    open(sys.argv[1], "w").write("\n".join(sorted(keys)) + "\n")
    print("candidates", len(smis), "ik1", len(keys))


if __name__ == "__main__":
    main()
