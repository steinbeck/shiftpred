#!/usr/bin/env python3
"""Apply exclusions and assign scaffold-grouped train/valid/test splits (ponder only, D-002).

Exclusions: every InChIKey first block listed in bench/exclusions/*.ik1 (gold set, AILSA benchmark,
structure revisions, decoy-set truths, ...) and every record id listed in sealed/*.recids.
Split: records are grouped by Murcko scaffold (atom-typed, not generic) (acyclic molecules by their InChIKey
first block); groups are assigned by a salted hash, so the split is deterministic and
independent of record order. Same constitution => same scaffold => same split.

Usage: make_splits.py RECORDS.jsonl.gz OUT.tsv [--valid 0.1 --test 0.1]
"""
import argparse
import glob
import gzip
import hashlib
import json
import os
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.chem import murcko_scaffold  # noqa: E402

PRIV = os.path.expanduser("~/shiftprediction-private")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("records")
    ap.add_argument("out")
    ap.add_argument("--valid", type=float, default=0.1)
    ap.add_argument("--test", type=float, default=0.1)
    ap.add_argument("--salt", default="shiftpred-v1")
    a = ap.parse_args()
    excl = set()
    for f in glob.glob(f"{PRIV}/bench/exclusions/*.ik1"):
        excl |= {l.strip() for l in open(f) if l.strip()}
    sealed = set()
    for f in glob.glob(f"{PRIV}/sealed/*.recids"):
        sealed |= {l.strip() for l in open(f) if l.strip()}
    n = {"excluded_ik1": 0, "sealed": 0, "train": 0, "valid": 0, "test": 0}
    scaf_cache = {}
    with gzip.open(a.records, "rt") as fh, open(a.out, "w") as out:
        out.write("rec_id\tik1\tscaffold_key\tsplit\n")
        for line in fh:
            r = json.loads(line)
            if r["ik1"] in excl:
                n["excluded_ik1"] += 1
                continue
            if r["rec_id"] in sealed:
                n["sealed"] += 1
                continue
            smi = r["smiles"]
            if smi not in scaf_cache:
                m = Chem.MolFromSmiles(smi)
                sc = murcko_scaffold(m, generic=False) if m is not None else ""
                scaf_cache[smi] = sc if sc else "acyclic:" + r["ik1"]
            key = scaf_cache[smi]
            u = int(hashlib.sha256((a.salt + key).encode()).hexdigest()[:12], 16) / 16 ** 12
            split = "test" if u < a.test else ("valid" if u < a.test + a.valid else "train")
            n[split] += 1
            out.write(f"{r['rec_id']}\t{r['ik1']}\t{hashlib.sha256(key.encode()).hexdigest()[:12]}\t{split}\n")
    n["exclusion_list_size"] = len(excl)
    n["sealed_list_size"] = len(sealed)
    print(json.dumps(n))


if __name__ == "__main__":
    main()
