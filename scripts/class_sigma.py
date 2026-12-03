#!/usr/bin/env python3
"""Per-carbon-class residual scale of a model on its validation split -> class_sigma.json.

  class_sigma.py MODEL_DIR RECORDS.jsonl.gz [preds file name, default preds_valid.tsv]
Scale = 1.4826 * median |residual| per fine carbon class (robust; used as sigma_class in scoring).
"""
import collections, gzip, json, os, sys
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.chem import carbon_class  # noqa: E402

mdir, records = sys.argv[1], sys.argv[2]
pf = sys.argv[3] if len(sys.argv) > 3 else "preds_valid.tsv"
res = collections.defaultdict(dict)
for line in open(os.path.join(mdir, pf)):
    if line.startswith("rec_id"):
        continue
    f = line.split("\t")
    res[f[0]][int(f[1])] = float(f[2]) - float(f[3])
by = collections.defaultdict(list)
with gzip.open(records, "rt") as fh:
    for line in fh:
        r = json.loads(line)
        if r["rec_id"] not in res:
            continue
        m = Chem.MolFromSmiles(r["smiles"])
        for a, e in res[r["rec_id"]].items():
            by[carbon_class(m.GetAtomWithIdx(a))].append(e)
allr = np.concatenate([np.array(v) for v in by.values()])
out = {k: float(1.4826 * np.median(np.abs(v))) for k, v in by.items() if len(v) >= 30}
out["_all"] = float(1.4826 * np.median(np.abs(allr)))
out["_n"] = {k: len(v) for k, v in by.items()}
json.dump(out, open(os.path.join(mdir, "class_sigma.json"), "w"), indent=1)
print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items() if k != "_n"}))
