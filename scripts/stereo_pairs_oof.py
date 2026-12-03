#!/usr/bin/env python3
"""Stereo diagnostic on out-of-fold predictions: diastereomer pairs (same constitution, different
full InChIKey, same solvent) inside the training split, each spectrum predicted by a fold model that
never saw it. Same statistics as stereo_pairs.py.  stereo_pairs_oof.py RECORDS OOF_GLOB OUT.json"""
import collections, glob, gzip, itertools, json, sys
import numpy as np
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
records, oof_glob, out = sys.argv[1:4]
oof = collections.defaultdict(dict)
for f in glob.glob(oof_glob):
    for line in open(f):
        x = line.rstrip("\n").split("\t")
        if x[0] != "rec_id":
            oof[x[0]][int(x[1])] = float(x[3])
groups = collections.defaultdict(list)
for line in gzip.open(records, "rt"):
    r = json.loads(line)
    if r["rec_id"] in oof and r.get("solvent"):
        groups[(r["ik1"], r["solvent"])].append(r)
rows, npairs = [], 0
for recs in groups.values():
    for a, b in itertools.combinations(recs[:6], 2):
        if a["inchikey"] == b["inchikey"]:
            continue
        ma, mb = Chem.MolFromSmiles(a["smiles"]), Chem.MolFromSmiles(b["smiles"])
        match = mb.GetSubstructMatch(ma, useChirality=False)
        if not match:
            continue
        npairs += 1
        ya, yb = dict(zip(a["atoms"], a["shifts"])), dict(zip(b["atoms"], b["shifts"]))
        pa, pb = oof[a["rec_id"]], oof[b["rec_id"]]
        for ia, ib in enumerate(match):
            if ia in ya and ib in yb and ia in pa and ib in pb:
                rows.append((ya[ia] - yb[ib], pa[ia] - pb[ib]))
d = np.array(rows); dm, dp = d[:, 0], d[:, 1]; big = np.abs(dm) >= 1.0
res = {"n_pairs": npairs, "n_atoms": int(len(d)), "mean_abs_dmeas": float(np.abs(dm).mean()),
       "mae_dpred_vs_dmeas": float(np.abs(dp - dm).mean()), "explained": float(1 - np.abs(dp - dm).mean() / np.abs(dm).mean()),
       "n_big": int(big.sum()), "mean_abs_dmeas_big": float(np.abs(dm[big]).mean()), "mae_big": float(np.abs(dp[big] - dm[big]).mean()),
       "explained_big": float(1 - np.abs(dp[big] - dm[big]).mean() / np.abs(dm[big]).mean()),
       "sign_agreement_big": float(np.mean(np.sign(dp[big]) == np.sign(dm[big]))),
       "corr_big": float(np.corrcoef(dm[big], dp[big])[0, 1])}
json.dump(res, open(out, "w"), indent=1)
print(json.dumps(res, indent=1))
