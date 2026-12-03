#!/usr/bin/env python3
"""Build the distillation corpus for the fast tier (ponder).

Writes three SMILES files under data/fast_corpus/:
  train.smi    canonical SMILES of all training-split records (RECORDS + SPLITS)
  coconut.smi  one structure per InChIKey first block from AILSA's COCONUT/nmrshiftdb index
  surge.smi    random constitutional isomers of training formulas with <= 14 heavy atoms
               (up to 60 per formula, reservoir-sampled from the full Surge stream, 20 s cap),
               i.e. the kind of unusual graphs a stochastic search visits.
Evaluation structures are removed later by fast_build.py --exclude.
"""
import gzip
import hashlib
import json
import os
import random
import sqlite3
import subprocess
import sys
import time

from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
P = os.path.expanduser("~/shiftprediction-private")
SURGE = os.path.expanduser("~/opt/surge-release/src/surge")


def main(records, splits, n_formulas=1500, cap=5.0, surge_only=False):
    out = f"{P}/data/fast_corpus"
    os.makedirs(out, exist_ok=True)
    if surge_only:
        train = {l.strip() for l in open(f"{out}/train.smi") if l.strip()}
        return surge_part(out, train, n_formulas, cap)
    sp = {}
    for line in open(splits):
        f = line.rstrip("\n").split("\t")
        if f[0] != "rec_id":
            sp[f[0]] = f[3]
    train = set()
    for line in gzip.open(records, "rt"):
        r = json.loads(line)
        if sp.get(r["rec_id"]) == "train":
            train.add(r["smiles"])
    open(f"{out}/train.smi", "w").write("\n".join(sorted(train)) + "\n")
    print("train", len(train), flush=True)
    idx = sqlite3.connect(f"file:{P}/raw/ailsa_db/ik1_index.sqlite?mode=ro", uri=True)
    seen, coco = set(), []
    for ik1, smi in idx.execute("select ik1, smiles from idx where smiles != '' order by compound_id"):
        if ik1 and ik1 not in seen:
            seen.add(ik1)
            coco.append(smi)
    open(f"{out}/coconut.smi", "w").write("\n".join(coco) + "\n")
    print("coconut", len(coco), flush=True)
    surge_part(out, train, n_formulas, cap)


def surge_part(out, train, n_formulas, cap):
    formulas = sorted({CalcMolFormula(m) for m in (Chem.MolFromSmiles(s) for s in train)
                       if m is not None and m.GetNumAtoms() <= 14 and not any(a.GetFormalCharge() for a in m.GetAtoms())})
    rnd = random.Random(7)
    rnd.shuffle(formulas)
    with open(f"{out}/surge.smi", "w") as fh:
        n = 0
        for k, fml in enumerate(formulas[:n_formulas]):
            res, cnt = [], 0
            rs = random.Random(int(hashlib.sha256(fml.encode()).hexdigest()[:8], 16))
            t0 = time.time()
            p = subprocess.Popen([SURGE, "-S", fml], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            for line in p.stdout:
                cnt += 1
                if len(res) < 60:
                    res.append(line.strip())
                else:
                    j = rs.randrange(cnt)
                    if j < 60:
                        res[j] = line.strip()
                if time.time() - t0 > cap:
                    p.kill()
                    break
            p.wait()
            fh.write("\n".join(res) + "\n")
            n += len(res)
            if k % 200 == 0:
                print("surge formulas", k, "structures", n, flush=True)
    print("done")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], surge_only="--surge-only" in sys.argv)
