#!/usr/bin/env python3
"""Raw-label calibration of the interval scale by 2-fold cross-fitting on the gold set (criterion 8).

The per-class (Mondrian) conformal quantiles fitted on nmrshiftdb2 validation data are calibrated for
literature labels (~0.5 ppm label noise, E-002); raw-FID labels are ~20x cleaner (E-004), so the same
intervals over-cover them. A single scale factor s on all quantiles is therefore fitted on raw labels:
gold compounds are split into two folds by a salted hash; s for fold k is the empirical level-quantile
of z = |y - mu| / (sigma * q_key(level)) over the other fold. Reported coverage on the gold set uses
only cross-fitted factors (no compound is covered by a factor it influenced). The final shipped
factor is the mean of the two fold factors; it is then applied unchanged to the sealed set.

  cross_conformal_gold.py MODEL_DIR GOLD_ATOMS.tsv OUT.json [--write-scale]
"""
import collections
import csv
import hashlib
import json
import math
import os
import sys

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.chem import carbon_class  # noqa: E402
from shiftpred.graph import HeavyGraph  # noqa: E402
from shiftpred.predict import Predictor  # noqa: E402
from shiftpred.support import mondrian_key  # noqa: E402

LEVELS = ("0.5", "0.8", "0.9", "0.95")


def qkey(cal, key, lev):
    qd = cal["by_class"].get(key) or cal["by_class"].get(key.split("|")[0]) or cal["pooled"]
    return qd[lev]


def main():
    mdir, gold, out = sys.argv[1:4]
    if "--sources" in sys.argv:
        keep = set(sys.argv[sys.argv.index("--sources") + 1].split(","))
    else:
        keep = None
    cal = json.load(open(os.path.join(mdir, "conformal.json")))
    cal.pop("scale", None)
    rows = [r for r in csv.DictReader(open(gold), delimiter="\t") if r["shift_solvent"]
            and (keep is None or r["source"] in keep)]
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault(r["gold_id"], []).append(r)
    p = Predictor.load(mdir)
    gids = list(by)
    mols = [Chem.MolFromSmiles(by[g][0]["smiles"]) for g in gids]
    res = p.predict_many([HeavyGraph.from_rdkit(m) for m in mols], [by[g][0]["solvent"] for g in gids])
    Z = {lev: [] for lev in LEVELS}
    fold = []
    for g, m, pr in zip(gids, mols, res):
        f = int(hashlib.sha256(("cc" + g).encode()).hexdigest()[:8], 16) % 2
        for r in by[g]:
            a = int(r["atom"])
            y, mu, sg = float(r["shift_solvent"]), pr[a]["shift"], pr[a]["sigma"]
            key = mondrian_key(carbon_class(m.GetAtomWithIdx(a)), pr[a].get("support"))
            for lev in LEVELS:
                Z[lev].append(abs(y - mu) / (sg * qkey(cal, key, lev)))
            fold.append(f)
    fold = np.array(fold)
    result = {"n_atoms": int(len(fold)), "n_compounds": len(gids), "levels": {}}
    for lev in LEVELS:
        z = np.array(Z[lev])
        L = float(lev)
        s = {}
        for k in (0, 1):
            other = np.sort(z[fold != k])
            n = len(other)
            s[k] = float(other[min(n, math.ceil((n + 1) * L)) - 1])
        cov = np.array([z[i] <= s[fold[i]] for i in range(len(z))])
        result["levels"][lev] = {"scale_fold0": s[0], "scale_fold1": s[1], "scale_final": (s[0] + s[1]) / 2,
                                 "coverage_crossfit": float(cov.mean()),
                                 "coverage_unscaled": float((z <= 1.0).mean())}
    # two-population rule (DECISIONS E-010): per fold choose s maximising the smallest distance to the
    # band edges over gold (other fold, raw labels) and the literature proxy curve; report gold coverage
    # with the fold's own factor (cross-fitted).
    if "--lit-curve" in sys.argv:
        lit = json.load(open(sys.argv[sys.argv.index("--lit-curve") + 1]))["coverage90_by_scale"]
        grid = sorted(float(k) for k in lit)
        z = np.array(Z["0.9"])
        chosen = {}
        for k in (0, 1):
            other = z[fold != k]
            best = None
            for sc in grid:
                cg = float((other <= sc).mean())
                cl = lit[str(sc)] if str(sc) in lit else lit[repr(sc)]
                margin = min(cg - 0.87, 0.93 - cg, cl - 0.87, 0.93 - cl)
                if best is None or margin > best[0]:
                    best = (margin, sc, cg, cl)
            chosen[k] = best
        cov = np.array([z[i] <= chosen[fold[i]][1] for i in range(len(z))])
        s_final = (chosen[0][1] + chosen[1][1]) / 2
        result["two_population"] = {"grid": grid, "fold_choices": {str(k): {"scale": v[1], "margin": v[0],
                                    "gold_other_cov": v[2], "lit_cov": v[3]} for k, v in chosen.items()},
                                    "coverage90_crossfit": float(cov.mean()), "scale_final": s_final,
                                    "lit_cov_at_final": lit.get(str(s_final))}
    json.dump(result, open(out, "w"), indent=1)
    print(json.dumps(result.get("two_population", result), indent=1))
    if "--write-scale" in sys.argv:
        cal2 = json.load(open(os.path.join(mdir, "conformal.json")))
        cal2["scale"] = result.get("two_population", {}).get("scale_final") or result["levels"]["0.9"]["scale_final"]
        cal2["scale_note"] = "raw-label factor from 2-fold cross-fitting on the gold set (cross_conformal_gold.py)"
        json.dump(cal2, open(os.path.join(mdir, "conformal.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
