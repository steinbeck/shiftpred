#!/usr/bin/env python3
"""Score an external record file with a model it never saw: MAE per family, spectrum-level stats.
  check_records.py MODEL_DIR RECORDS.jsonl.gz OUT.json [exclusion ik1 files...]"""
import collections, glob, gzip, json, os, sys
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.graph import HeavyGraph  # noqa: E402
from shiftpred.predict import Predictor  # noqa: E402
mdir, rec, out = sys.argv[1:4]
excl = set()
for f in sys.argv[4:]:
    excl |= {l.strip() for l in open(f) if l.strip()}
p = Predictor.load(mdir)
recs = [json.loads(l) for l in gzip.open(rec, "rt")]
recs = [r for r in recs if r["ik1"] not in excl]
res = collections.defaultdict(list); spec = collections.defaultdict(list)
for i in range(0, len(recs), 256):
    ch = recs[i:i + 256]
    graphs = [HeavyGraph.from_rdkit(Chem.MolFromSmiles(r["smiles"])) for r in ch]
    pr = p.predict_many(graphs, [r.get("solvent") for r in ch])
    for r, pp in zip(ch, pr):
        e = np.array([y - pp[a]["shift"] for a, y in zip(r["atoms"], r["shifts"]) if a in pp])
        if len(e) == 0:
            continue
        fam = r.get("family", r["source"])
        res[fam] += list(np.abs(e))
        spec[fam].append((float(np.median(e)), float(np.mean(np.abs(e - np.median(e))))))
summ = {}
for fam in res:
    a = np.array(res[fam]); s = np.array(spec[fam])
    summ[fam] = {"n_spectra": len(s), "n_atoms": int(len(a)), "mae": float(a.mean()), "median_abs": float(np.median(a)),
                 "frac_gt_5ppm": float((a > 5).mean()), "frac_spectra_offset_gt_1": float((np.abs(s[:, 0]) > 1).mean()),
                 "frac_spectra_mae_after_offset_gt_4": float((s[:, 1] > 4).mean())}
json.dump(summ, open(out, "w"), indent=1)
print(json.dumps(summ, indent=1))
