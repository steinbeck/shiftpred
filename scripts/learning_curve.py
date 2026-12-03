#!/usr/bin/env python3
"""Learning curves per carbon class (criterion 1): data-limited or model-limited?

Reads models trained on fractions of the training split (train.py --frac f, same seed/split) and
their validation predictions; per fine and coarse carbon class: MAE vs number of training
spectra, a power-law fit MAE(n) = a * n^-b + c on the fractions, and the slope at n_max
(d log MAE / d log n). A class whose MAE still falls steeply at full data (|slope| >= 0.1) is
called data-limited; one that has flattened at a level well above the replicate floor is
model-limited.

  learning_curve.py RECORDS.jsonl.gz OUT.json DIR_f010 DIR_f025 DIR_f050 DIR_f100 ...
"""
import collections
import gzip
import json
import os
import sys

import numpy as np
from rdkit import Chem, RDLogger
from scipy.optimize import curve_fit

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.chem import COARSE_OF, carbon_class  # noqa: E402


def main():
    records, out_path, dirs = sys.argv[1], sys.argv[2], sys.argv[3:]
    preds = []
    for d in dirs:
        cfg = json.load(open(os.path.join(d, "config.json")))
        res = collections.defaultdict(dict)
        for line in open(os.path.join(d, "preds_valid.tsv")):
            if line.startswith("rec_id"):
                continue
            f = line.split("\t")
            res[f[0]][int(f[1])] = abs(float(f[2]) - float(f[3]))
        preds.append((cfg["n_train"], res))
    need = set().union(*[set(r) for _, r in preds])
    cls_of = {}
    with gzip.open(records, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if r["rec_id"] in need:
                m = Chem.MolFromSmiles(r["smiles"])
                cls_of[r["rec_id"]] = {a: carbon_class(m.GetAtomWithIdx(a)) for a in r["atoms"]}
    out = {"n_train": [n for n, _ in preds], "fine": {}, "coarse": {}}
    for level, mapper in (("fine", lambda c: c), ("coarse", lambda c: COARSE_OF[c])):
        curves = collections.defaultdict(list)
        for n, res in preds:
            acc = collections.defaultdict(list)
            for rid, d in res.items():
                for a, e in d.items():
                    acc[mapper(cls_of[rid][a])].append(e)
            acc["all"] = [e for d in res.values() for e in d.values()]
            for k, v in acc.items():
                curves[k].append((n, float(np.mean(v)), len(v)))
        for k, pts in curves.items():
            pts.sort()
            ns = np.array([p[0] for p in pts], float)
            ms = np.array([p[1] for p in pts])
            fit = None
            if len(pts) >= 4:
                try:
                    popt, _ = curve_fit(lambda x, a, b, c: a * x ** (-b) + c, ns, ms,
                                        p0=(ms[0] * ns[0] ** 0.3, 0.3, ms[-1] * 0.5), maxfev=20000,
                                        bounds=([0, 0, 0], [np.inf, 3, np.inf]))
                    a, b, c = popt
                    n1 = ns[-1]
                    slope = -b * a * n1 ** (-b) / (a * n1 ** (-b) + c)
                    fit = {"a": float(a), "b": float(b), "asymptote_c": float(c), "slope_at_nmax": float(slope),
                           "verdict": "data-limited" if slope <= -0.1 else "flattening"}
                except Exception as exc:  # noqa: BLE001
                    fit = {"error": str(exc)[:80]}
            if len(pts) >= 2:
                emp = float(np.log(ms[-1] / ms[-2]) / np.log(ns[-1] / ns[-2]))
            else:
                emp = None
            out[level][k] = {"points": pts, "fit": fit, "empirical_last_slope": emp}
    json.dump(out, open(out_path, "w"), indent=1)
    for k, v in out["coarse"].items():
        print(k, [round(p[1], 3) for p in v["points"]], v["fit"] and {kk: round(vv, 3) if isinstance(vv, float) else vv
                                                                         for kk, vv in v["fit"].items()})


if __name__ == "__main__":
    main()
