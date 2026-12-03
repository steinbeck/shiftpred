#!/usr/bin/env python3
"""Build the HOSE baseline from the training split and predict valid/test (ponder).

  hose_baseline.py --records R.jsonl.gz --splits S.tsv --out artefacts/models/hose_dev0 [--max-radius 5]
Writes hose_table.pkl, preds_valid.tsv, preds_test.tsv (rec_id atom y mu sigma radius count).
"""
import argparse
import gzip
import json
import os
import sys
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.baselines.hose import HoseTable  # noqa: E402

TABLE = None


def _pred(args):
    rid, smiles, atoms, shifts = args
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    out = []
    for a, y in zip(atoms, shifts):
        mu, r, n, sd = TABLE.predict_atom(m, a)
        out.append((rid, a, y, mu, sd, r, n))
    return out


def main():
    global TABLE
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-radius", type=int, default=5)
    ap.add_argument("--procs", type=int, default=20)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    split_of = {}
    for line in open(a.splits):
        if not line.startswith("rec_id"):
            f = line.rstrip("\n").split("\t")
            split_of[f[0]] = f[3]
    recs = {"train": [], "valid": [], "test": []}
    with gzip.open(a.records, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            sp = split_of.get(r["rec_id"])
            if sp:
                keep = [i for i, fl in enumerate(r["flags"]) if "mult_mismatch" not in fl]
                recs[sp].append((r["rec_id"], r["smiles"], [r["atoms"][i] for i in keep],
                                 [r["shifts"][i] for i in keep]))
    TABLE = HoseTable(a.max_radius).build(((s, at, y) for _, s, at, y in recs["train"]), processes=a.procs)
    TABLE.save(os.path.join(a.out, "hose_table.pkl"))
    print("table sizes", [len(t) for t in TABLE.tables], flush=True)
    for sp in ("valid", "test"):
        with Pool(a.procs) as pool:
            res = [x for chunk in pool.imap(_pred, recs[sp], chunksize=32) for x in chunk]
        with open(os.path.join(a.out, f"preds_{sp}.tsv"), "w") as f:
            f.write("rec_id\tatom\ty\tmu\tsigma\tradius\tcount\n")
            for p in res:
                f.write("%s\t%d\t%.3f\t%.3f\t%.3f\t%d\t%d\n" % p)
        err = np.array([abs(p[2] - p[3]) for p in res])
        rad = np.array([p[5] for p in res])
        print(sp, "MAE", round(float(err.mean()), 4), "fallback frac", round(float((rad == 0).mean()), 4),
              "radius dist", np.bincount(rad, minlength=a.max_radius + 1).tolist(), flush=True)


if __name__ == "__main__":
    main()
