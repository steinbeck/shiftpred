#!/usr/bin/env python3
"""Additional structure-revision cases for referee 4a (ponder), same protocol as build_4a.py.

Candidates = [original, revised]; truth = revised; peaks = the 13C list measured on the original
sample, expanded by carbon multiplicity, H counts unknown. A case is dropped if the original or the
revised constitution (InChIKey first block) occurs in any training input of the shipped models
(bench/seen/*.ik1) or in the existing revision set.
  build_4a_extra.py IN.jsonl OUT_cases.jsonl
"""
import ast
import glob
import json
import os
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.gold.process import canonical_solvent  # noqa: E402

P = os.path.expanduser("~/shiftprediction-private")


def main():
    src, out = sys.argv[1], sys.argv[2]
    seen = set()
    for f in glob.glob(f"{P}/bench/seen/*.ik1"):
        seen |= {l.strip() for l in open(f) if l.strip()}
    old = {l.strip() for l in open(f"{P}/bench/exclusions/revisions.ik1") if l.strip()}
    n = {"read": 0, "written": 0, "seen_in_training": 0, "in_existing_set": 0, "parse": 0}
    new_ik = set()
    with open(out, "w") as fh:
        for line in open(src):
            r = json.loads(line)
            n["read"] += 1

            def lst(x):
                return x if isinstance(x, list) else ast.literal_eval(x)

            shifts = lst(r["measured_13c"])
            mult = lst(r.get("n_carbons") or "[]") or [1] * len(shifts)
            peaks = [(float(s), None) for s, k in zip(shifts, mult) for _ in range(int(k or 1))]
            mo, mr = Chem.MolFromSmiles(r["original_smiles"]), Chem.MolFromSmiles(r["revised_smiles"])
            if mo is None or mr is None:
                n["parse"] += 1
                continue
            iks = {Chem.MolToInchiKey(m).split("-")[0] for m in (mo, mr)}
            if iks & seen:
                n["seen_in_training"] += 1
                continue
            if iks & old:
                n["in_existing_set"] += 1
                continue
            so, sr = Chem.MolToSmiles(mo), Chem.MolToSmiles(mr)
            solv = (r.get("solvent") or "").replace("-d6", "").replace("-d4", "").replace("-d", "")
            fh.write(json.dumps({"case": "rev2:" + r["case_id"], "source": "revision", "kind": r["revision_kind"],
                                 "confidence": r.get("confidence"),
                                 "formula_changed": r.get("formula_original") != r.get("formula_revised"),
                                 "peaks": peaks, "candidates": [so, sr], "truth_index": 1,
                                 "solvent": canonical_solvent(solv)}) + "\n")
            new_ik |= iks
            n["written"] += 1
    open(f"{P}/bench/exclusions/revisions_extra.ik1", "w").write("\n".join(sorted(new_ik)) + "\n")
    print(n)


if __name__ == "__main__":
    main()
