#!/usr/bin/env python3
"""Calibration decoy problems for the DP4-style posterior (ponder; independent of 4a/4b).

From the validation split (never trained on): spectra assigning every carbon, <= 14 heavy atoms,
neutral; observed data = (shift, H count) per carbon; decoys = up to 199 Surge isomers with the same
multiset of carbon H counts (reservoir sample, 60 s cap per formula). The posterior parameters
(kappa, nu, T, eps, norm) are fitted on these problems once and then applied unchanged to the
discrimination referees.

  build_calib_decoys.py RECORDS.jsonl.gz SPLITS.tsv OUT.jsonl [--max 250]
"""
import gzip
import hashlib
import json
import random
import subprocess
import sys
import time

from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
SURGE = __import__("os").path.expanduser("~/opt/surge-release/src/surge")


def hkey(m):
    return tuple(sorted(a.GetTotalNumHs() for a in m.GetAtoms() if a.GetSymbol() == "C"))


def main(records, splits, out, nmax=250):
    sp = {}
    for line in open(splits):
        f = line.rstrip("\n").split("\t")
        if f[0] != "rec_id":
            sp[f[0]] = f[3]
    cands = []
    for line in gzip.open(records, "rt"):
        r = json.loads(line)
        if sp.get(r["rec_id"]) != "valid" or r["n_heavy"] > 12 or r["n_heavy"] < 7:
            continue
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None or any(a.GetFormalCharge() for a in m.GetAtoms()):
            continue
        carbons = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "C"]
        if sorted(r["atoms"]) != carbons:
            continue
        cands.append((r, m))
    cands.sort(key=lambda t: hashlib.sha256(t[0]["rec_id"].encode()).hexdigest())
    seen, n = set(), 0
    with open(out, "w") as fh:
        for r, m in cands:
            if n >= nmax or r["ik1"] in seen:
                continue
            seen.add(r["ik1"])
            fml, want = CalcMolFormula(m), hkey(m)
            tk = Chem.MolToInchiKey(m).split("-")[0]
            rnd = random.Random(int(hashlib.sha256(r["rec_id"].encode()).hexdigest()[:8], 16))
            res, k, t0 = [], 0, time.time()
            p = subprocess.Popen([SURGE, "-S", fml], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            for s in p.stdout:
                if time.time() - t0 > 15:
                    p.kill()
                    break
                d = Chem.MolFromSmiles(s.strip())
                if d is None or hkey(d) != want or Chem.MolToInchiKey(d).split("-")[0] == tk:
                    continue
                k += 1
                cs = Chem.MolToSmiles(d)
                if len(res) < 199:
                    res.append(cs)
                elif rnd.randrange(k) < 199:
                    res[rnd.randrange(199)] = cs
            p.wait()
            if len(res) < 5:
                continue
            truth = Chem.MolToSmiles(m)
            cl = sorted(set(res) | {truth})
            nh = {a.GetIdx(): a.GetTotalNumHs() for a in m.GetAtoms()}
            fh.write(json.dumps({"case": "calib:" + r["rec_id"], "source": "calib", "solvent": r.get("solvent"),
                                 "peaks": [[y, nh[a]] for a, y in zip(r["atoms"], r["shifts"])],
                                 "candidates": cl, "truth_index": cl.index(truth)}) + "\n")
            fh.flush()
            n += 1
    print("calibration problems", n)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], int(a[a.index("--max") + 1]) if "--max" in a else 200)
