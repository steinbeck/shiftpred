#!/usr/bin/env python3
"""Discrimination referee 4a: structure revisions (ponder). Candidates = [original, revised];
truth = revised; observed data = the published 13C list of the sample on which the original
structure was proposed (expanded by the stated carbon multiplicities). Also writes the
exclusion list (both structures, InChIKey first block)."""
import ast, json, os, sys
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.gold.process import canonical_solvent  # noqa: E402
P = os.path.expanduser("~/shiftprediction-private")
out = open(f"{P}/bench/4a/revision_cases.jsonl", "w") if os.makedirs(f"{P}/bench/4a", exist_ok=True) is None else None
ik = set(); n = 0
for line in open(f"{P}/bench/revisions/revisions.jsonl"):
    r = json.loads(line)
    def lst(x):
        return x if isinstance(x, list) else ast.literal_eval(x)
    shifts = lst(r["measured_13c"]); mult = lst(r.get("n_carbons") or "[]") or [1] * len(shifts)
    peaks = [(float(s), None) for s, k in zip(shifts, mult) for _ in range(int(k or 1))]
    mo, mr = Chem.MolFromSmiles(r["original_smiles"]), Chem.MolFromSmiles(r["revised_smiles"])
    if mo is None or mr is None:
        continue
    so, sr = Chem.MolToSmiles(mo), Chem.MolToSmiles(mr)
    for m in (mo, mr):
        ik.add(Chem.MolToInchiKey(m).split("-")[0])
    obj = {"case": "rev:" + r["case_id"], "source": "revision", "kind": r["revision_kind"], "confidence": r.get("confidence"),
           "formula_changed": r.get("formula_original") != r.get("formula_revised"), "peaks": peaks,
           "candidates": [so, sr], "truth_index": 1, "solvent": canonical_solvent((r.get("solvent") or "").replace("-d6", "").replace("-d4", "").replace("-d", ""))}
    out.write(json.dumps(obj) + "\n"); n += 1
open(f"{P}/bench/exclusions/revisions.ik1", "w").write("\n".join(sorted(ik)) + "\n")
print("cases", n, "exclusion ik1", len(ik))
