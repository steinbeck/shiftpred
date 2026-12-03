#!/usr/bin/env python3
"""Criterion 1: split the accurate tier's gold-set error into components (ponder).

Inputs: eval_gold.py preds.tsv (columns gold_id source solvent atom y <model> ... hose_radius), the
physical floor (E-004 JSON copied from Sheldon, numbers only), and optionally out-of-fold predictions
on diastereomer pairs (noise_floor.py pairs) for the stereo diagnostic.
Components (ppm, additive by construction, in this order):
  data_noise        gold reference noise = physical replicate floor on the scale used
  referencing       MAE - MAE after removing each molecule's median signed error (beyond noise)
  unseen_env        excess error of atoms whose environment the training set does not support
                    (HOSE match radius <= 2) over well-supported atoms (radius >= 4), weighted by
                    their share of atoms, computed after offset removal
  stereo_conf       excess error of sp3 carbons within 2 bonds of a stereocentre over sp3 carbons
                    farther away (supported atoms only), weighted by their share
  model             remainder
Usage: error_budget.py GOLD_ATOMS.tsv PREDS.tsv MODEL_COLUMN FLOOR_JSON OUT.json
"""
import collections
import csv
import json
import sys

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def budget(gold_atoms, preds, col, floor_json):
    rows = list(csv.DictReader(open(preds), delimiter="\t"))
    smi = {}
    for r in csv.DictReader(open(gold_atoms), delimiter="\t"):
        smi[r["gold_id"]] = r["smiles"]
    floor = json.load(open(floor_json))
    noise = floor["by_scale"]["solvent"]["all"]["floor_mae"]
    by = collections.defaultdict(list)
    for r in rows:
        by[r["gold_id"]].append(r)
    E, EO, R, NEAR, SP3 = [], [], [], [], []
    for g, rr in by.items():
        m = Chem.MolFromSmiles(smi[g])
        Chem.AssignStereochemistry(m, cleanIt=True, force=True)
        centres = [a.GetIdx() for a in m.GetAtoms() if a.HasProp("_CIPCode") or a.HasProp("_ChiralityPossible")]
        dm = Chem.GetDistanceMatrix(m)
        y = np.array([float(r["y"]) for r in rr])
        p = np.array([float(r[col]) for r in rr])
        e = p - y
        med = float(np.median(e))
        for r, ei in zip(rr, e):
            a = int(r["atom"])
            E.append(abs(ei))
            EO.append(abs(ei - med))
            R.append(int(r.get("hose_radius", -1)))
            NEAR.append(bool(centres) and min(dm[a][c] for c in centres) <= 2)
            at = m.GetAtomWithIdx(a)
            SP3.append(at.GetHybridization() == Chem.HybridizationType.SP3)
    E, EO, R, NEAR, SP3 = map(np.array, (E, EO, R, NEAR, SP3))
    total = float(E.mean())
    referencing = max(0.0, total - float(EO.mean()))
    low, high = R <= 2, R >= 4
    unseen = float(low.mean() * (EO[low].mean() - EO[high].mean())) if low.any() and high.any() else 0.0
    unseen = max(0.0, unseen)
    sup = R >= 3
    near, far = sup & SP3 & NEAR, sup & SP3 & ~NEAR
    stereo = float(near.mean() * (EO[near].mean() - EO[far].mean())) if near.any() and far.any() else 0.0
    stereo = max(0.0, stereo)
    model = total - noise - referencing - unseen - stereo
    rad_tab = {str(k): {"n": int((R == k).sum()), "mae_offset_free": float(EO[R == k].mean())}
               for k in sorted(set(R.tolist())) if (R == k).sum() >= 10}
    return {"scale": "13C-solvent", "n_atoms": int(len(E)), "total": total, "data_noise": noise,
            "referencing": referencing, "unseen_environments": unseen, "stereo_conformation": stereo,
            "model": model, "mae_after_offset_removal": float(EO.mean()), "by_hose_radius": rad_tab,
            "share_low_support": float(low.mean()), "share_sp3_near_stereocentre": float(near.mean()),
            "mae_sp3_near_vs_far": [float(EO[near].mean()) if near.any() else None,
                                    float(EO[far].mean()) if far.any() else None]}


if __name__ == "__main__":
    gold_atoms, preds, col, floor_json, out = sys.argv[1:6]
    b = budget(gold_atoms, preds, col, floor_json)
    json.dump(b, open(out, "w"), indent=1)
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in b.items() if k != "by_hose_radius"}, indent=1))
    print({k: (v["n"], round(v["mae_offset_free"], 3)) for k, v in b["by_hose_radius"].items()})
