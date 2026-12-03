#!/usr/bin/env python3
"""Fit per-class split-conformal multipliers on a model's validation predictions -> conformal.json.
  calibrate.py MODEL_DIR RECORDS.jsonl.gz [PREDS=preds_valid.tsv]"""
import collections, gzip, json, os, sys
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.chem import carbon_class  # noqa: E402
from shiftpred.uncertainty import coverage, fit_conformal, save  # noqa: E402
mdir, records = sys.argv[1], sys.argv[2]
pf = sys.argv[3] if len(sys.argv) > 3 else "preds_valid.tsv"
pr = collections.defaultdict(dict)
for line in open(os.path.join(mdir, pf)):
    if not line.startswith("rec_id"):
        f = line.rstrip("\n").split("\t"); pr[f[0]][int(f[1])] = (float(f[2]), float(f[3]), float(f[4]))
sup = None
if os.path.exists(os.path.join(mdir, "support.spft")):
    from shiftpred.graph import HeavyGraph
    from shiftpred.support import Support, mondrian_key
    sup = Support.load(os.path.join(mdir, "support.spft"))
C, Y, M, S = [], [], [], []
with gzip.open(records, "rt") as fh:
    for line in fh:
        r = json.loads(line)
        if r["rec_id"] in pr:
            m = Chem.MolFromSmiles(r["smiles"])
            rad = sup.radii(HeavyGraph.from_rdkit(m)) if sup else None
            for a, (y, mu, s) in pr[r["rec_id"]].items():
                c = carbon_class(m.GetAtomWithIdx(a))
                C.append(mondrian_key(c, rad[a]) if sup else c); Y.append(y); M.append(mu); S.append(s)
cal = fit_conformal(C, Y, M, S)
save(cal, os.path.join(mdir, "conformal.json"))
print("pooled q", {k: round(v, 3) for k, v in cal["pooled"].items()}, "n classes", len(cal["by_class"]),
      "in-sample cov90", round(coverage(cal, C, Y, M, S, 0.9), 4))
