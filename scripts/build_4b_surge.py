#!/usr/bin/env python3
"""Discrimination referee 4b, Surge part: constitutional isomers matching the measured multiplicities.

For each source case (AILSA LSD cases from bench/4b/ailsa_cases.jsonl, gold compounds with complete
multiplicity information) with <= MAX_HEAVY heavy atoms: enumerate all constitutional isomers of
the formula with Surge, keep those whose multiset of carbon H counts equals the measured one,
reservoir-sample up to MAX_CAND-1 decoys (deterministic seed per case) and add the truth.
Run on ponder (reads truths). Output bench/4b/surge_cases.jsonl.
"""
import collections
import hashlib
import json
import os
import random
import subprocess
import sys
import time

from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

RDLogger.DisableLog("rdApp.*")
PRIV = os.path.expanduser("~/shiftprediction-private")
SURGE = os.path.expanduser("~/opt/surge-release/src/surge")
MAX_HEAVY = 14
MAX_CAND = 1000
TIME_CAP = 600


def hcount_key(mol):
    return tuple(sorted(a.GetTotalNumHs() for a in mol.GetAtoms() if a.GetSymbol() == "C"))


def one_case(c):
    """Surge decoys for one source case; returns (stats_key, case_object or None)."""
    truth = Chem.MolFromSmiles(c["candidates"][c["truth_index"]])
    if truth is None or any(a.GetFormalCharge() for a in truth.GetAtoms()):
        return "skip_charge_or_parse", None
    if truth.GetNumAtoms() > MAX_HEAVY:
        return "skip_size", None
    formula = CalcMolFormula(truth)
    want = tuple(sorted(h for _, h in c["peaks"]))
    if want != hcount_key(truth):
        return "skip_peaks_vs_truth_hcount", None
    t_ik1 = Chem.MolToInchiKey(truth).split("-")[0]
    rnd = random.Random(int(hashlib.sha256(("surge" + c["case"]).encode()).hexdigest()[:8], 16))
    res, n_iso, n_match, seen_truth = [], 0, 0, False
    t0 = time.time()
    proc = subprocess.Popen([SURGE, "-S", formula], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    truncated = False
    for s in proc.stdout:
        n_iso += 1
        m = Chem.MolFromSmiles(s.strip())
        if m is None or hcount_key(m) != want:
            continue
        if Chem.MolToInchiKey(m).split("-")[0] == t_ik1:
            seen_truth = True
            continue
        n_match += 1
        cs = Chem.MolToSmiles(m)
        if len(res) < MAX_CAND - 1:
            res.append(cs)
        else:
            j = rnd.randrange(n_match)
            if j < MAX_CAND - 1:
                res[j] = cs
        if time.time() - t0 > TIME_CAP:
            truncated = True
            proc.kill()
            break
    proc.wait()
    if not seen_truth and not truncated:
        return "truth_not_generated", None
    if not res:
        return "no_decoys", None
    cands = sorted(set(sorted(res) + [Chem.MolToSmiles(truth)]))
    return "used", {"case": c["case"] + ":surge", "source": "surge", "formula": formula, "n_isomers": n_iso,
                    "n_multiplicity_matched": n_match + 1, "truncated": truncated, "peaks": c["peaks"],
                    "candidates": cands, "truth_index": cands.index(Chem.MolToSmiles(truth)),
                    "solvent": c.get("solvent"), "origin": c.get("origin", "ailsa")}


def main(src_files, path=None, procs=1):
    from multiprocessing import Pool

    path = path or f"{PRIV}/bench/4b/surge_cases.jsonl"
    done = set()
    if os.path.exists(path):
        done = {json.loads(l)["case"] for l in open(path)}
    todo = [json.loads(l) for f in src_files for l in open(f)]
    todo = [c for c in todo if c["case"] + ":surge" not in done]
    out = open(path, "a")
    stats = collections.Counter()
    with Pool(procs) as pool:
        for key, obj in pool.imap_unordered(one_case, todo):
            stats[key] += 1
            if obj:
                out.write(json.dumps(obj) + "\n")
                out.flush()
                print(obj["case"], obj["formula"], obj["n_isomers"], obj["n_multiplicity_matched"], obj["truncated"],
                      flush=True)
    print(json.dumps(stats))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--procs", type=int, default=1)
    ap.add_argument("src", nargs="+")
    a = ap.parse_args()
    main(a.src, a.out, a.procs)
