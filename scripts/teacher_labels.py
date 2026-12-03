#!/usr/bin/env python3
"""Teacher labels for distilling the accurate-tier ensemble into a single student network.

The ensemble predicts every carbon of every corpus molecule (CPU, many processes, one thread each).
Molecules whose InChIKey first block is in any exclusion list are skipped (no evaluation structure
ever gets a teacher label).
Output JSONL.gz: {"smiles", "atoms": [carbon indices], "mu": [...], "sigma": [...]}.

  teacher_labels.py --teacher ENS_DIR --out OUT.jsonl.gz --exclude A.ik1 ... corpus1.smi [corpus2.smi ...]
"""
import argparse
import gzip
import json
import os
import sys
from multiprocessing import Pool

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
T = None
EXCL = None


def init(teacher, excl):
    global T, EXCL
    import torch

    torch.set_num_threads(1)
    from shiftpred.predict import Predictor

    import os as _os

    T = Predictor.load(teacher, device=_os.environ.get("SP_DEVICE", "cpu"))
    T.support = None
    EXCL = excl


def work(chunk):
    from rdkit import Chem, RDLogger

    from shiftpred.graph import HeavyGraph

    RDLogger.DisableLog("rdApp.*")
    gs, smis = [], []
    for s in chunk:
        m = Chem.MolFromSmiles(s)
        if m is None or m.GetNumAtoms() > 100 or m.GetNumAtoms() < 3:
            continue
        try:
            if Chem.MolToInchiKey(m).split("-")[0] in EXCL:
                continue
        except Exception:  # noqa: BLE001
            continue
        smis.append(Chem.MolToSmiles(m))
    for s in smis:
        gs.append(HeavyGraph.from_rdkit(Chem.MolFromSmiles(s)))
    if not gs:
        return []
    res = T.predict_many(gs, [None] * len(gs))
    out = []
    for s, r in zip(smis, res):
        atoms = sorted(r)
        out.append(json.dumps({"smiles": s, "atoms": atoms, "mu": [round(r[a]["shift"], 3) for a in atoms],
                               "sigma": [round(r[a]["sigma"], 3) for a in atoms]}))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("--max", type=int, default=0)
    ap.add_argument("corpus", nargs="+")
    a = ap.parse_args()
    excl = set()
    for f in a.exclude:
        excl |= {l.strip() for l in open(f) if l.strip()}
    smiles = []
    for f in a.corpus:
        opener = gzip.open if f.endswith(".gz") else open
        with opener(f, "rt") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                smiles.append(json.loads(line)["smiles"] if line.startswith("{") else line.split()[0])
    smiles = sorted(set(smiles))
    if a.max:
        smiles = smiles[: a.max]
    chunks = [smiles[i:i + 400] for i in range(0, len(smiles), 400)]
    n = 0
    with gzip.open(a.out, "wt") as out, Pool(a.procs, initializer=init, initargs=(a.teacher, excl)) as pool:
        for k, lines in enumerate(pool.imap_unordered(work, chunks)):
            for l in lines:
                out.write(l + "\n")
            n += len(lines)
            if k % 50 == 0:
                print(f"chunks {k}/{len(chunks)} labelled {n}", flush=True)
    print("labelled molecules", n)


if __name__ == "__main__":
    main()
