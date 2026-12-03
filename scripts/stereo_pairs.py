#!/usr/bin/env python3
"""Stereo diagnostic: can a model reproduce measured shift differences between diastereomers?

Pairs of measured spectra with the same constitution (InChIKey first block), different full InChIKey
(different configuration) and the same solvent, both in the valid/test splits (unseen by the model).
Atoms are mapped by substructure isomorphism ignoring stereo. Per atom: measured difference
d_meas = y_A - y_B, predicted d_pred = mu_A - mu_B. Reported: mean |d_meas| (what a stereo-blind
model must miss), MAE(d_pred - d_meas), the fraction of |d_meas| explained
1 - MAE(d_pred - d_meas) / mean|d_meas|, and the same restricted to |d_meas| >= 1 ppm.
  stereo_pairs.py RECORDS.jsonl.gz SPLITS.tsv OUT.json MODEL_DIR [MODEL_DIR ...]
"""
import collections
import gzip
import itertools
import json
import os
import sys

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.graph import HeavyGraph  # noqa: E402
from shiftpred.predict import Predictor  # noqa: E402


def main():
    records, splits, out, *models = sys.argv[1:]
    sp = {}
    for line in open(splits):
        f = line.rstrip("\n").split("\t")
        if f[0] != "rec_id":
            sp[f[0]] = f[3]
    groups = collections.defaultdict(list)
    for line in gzip.open(records, "rt"):
        r = json.loads(line)
        if sp.get(r["rec_id"]) in ("valid", "test") and r.get("solvent"):
            groups[(r["ik1"], r["solvent"])].append(r)
    pairs = []
    for recs in groups.values():
        for a, b in itertools.combinations(recs[:6], 2):
            if a["inchikey"] != b["inchikey"]:
                pairs.append((a, b))
    preds = {m: Predictor.load(m) for m in models}
    res = {"n_pairs": len(pairs)}
    rows = collections.defaultdict(list)
    for a, b in pairs:
        ma, mb = Chem.MolFromSmiles(a["smiles"]), Chem.MolFromSmiles(b["smiles"])
        match = mb.GetSubstructMatch(ma, useChirality=False)
        if not match:
            continue
        ya, yb = dict(zip(a["atoms"], a["shifts"])), dict(zip(b["atoms"], b["shifts"]))
        out_pred = {}
        for m, p in preds.items():
            pa, pb = p.predict_many([HeavyGraph.from_rdkit(ma), HeavyGraph.from_rdkit(mb)], [a["solvent"], b["solvent"]])
            out_pred[m] = (pa, pb)
        for ia, ib in enumerate(match):
            if ia in ya and ib in yb:
                dm = ya[ia] - yb[ib]
                for m, (pa, pb) in out_pred.items():
                    rows[m].append((dm, pa[ia]["shift"] - pb[ib]["shift"]))
    for m, rr in rows.items():
        d = np.array(rr)
        dm, dp = d[:, 0], d[:, 1]
        big = np.abs(dm) >= 1.0
        res[os.path.basename(m.rstrip("/"))] = {
            "n_atoms": int(len(d)), "mean_abs_dmeas": float(np.abs(dm).mean()),
            "mae_dpred_vs_dmeas": float(np.abs(dp - dm).mean()),
            "explained": float(1 - np.abs(dp - dm).mean() / np.abs(dm).mean()),
            "n_big": int(big.sum()), "mean_abs_dmeas_big": float(np.abs(dm[big]).mean()) if big.any() else None,
            "mae_big": float(np.abs(dp[big] - dm[big]).mean()) if big.any() else None,
            "sign_agreement_big": float(np.mean(np.sign(dp[big]) == np.sign(dm[big]))) if big.any() else None}
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
