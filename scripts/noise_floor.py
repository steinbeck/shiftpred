#!/usr/bin/env python3
"""Criterion 1: experimental noise floor from replicate assigned spectra of one constitution.

Pairs of measured 13C spectra (different records) of the same constitution (InChIKey first block)
in the same canonical solvent. Atoms are mapped between the two structures by substructure
isomorphism ignoring stereo; symmetry-equivalent carbons are averaged within each spectrum
first. Pairs that agree exactly on every carbon are treated as copies, not independent
measurements, and dropped. Per pair the median difference is the referencing offset.

Reported per fine/coarse carbon class and solvent:
  replicate MAE (|d|), per-measurement floor ~ MAE/sqrt(2), the same after removing the pair's
  median offset (offset-free floor), and the fraction of the floor explained by referencing.
Usage: noise_floor.py RECORDS.jsonl.gz OUT.json [--source-tag nsdb]
"""
import collections
import gzip
import itertools
import json
import sys

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0] + "/src")
from shiftpred.chem import COARSE_OF, carbon_class, symmetry_classes  # noqa: E402


def sym_avg(mol, atoms, shifts):
    sc = symmetry_classes(mol)
    d = collections.defaultdict(list)
    for a, y in zip(atoms, shifts):
        d[sc[a]].append(y)
    return {k: float(np.mean(v)) for k, v in d.items()}, sc


def main(records, out_path):
    groups = collections.defaultdict(list)
    with gzip.open(records, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if not r.get("solvent"):
                continue
            keep = [i for i, f in enumerate(r["flags"]) if "mult_mismatch" not in f]
            groups[(r["ik1"], r["solvent"])].append((r["rec_id"], r["smiles"], [r["atoms"][i] for i in keep],
                                                     [r["shifts"][i] for i in keep], r.get("inchikey")))
    rows = []  # (solvent, fine class, d, d_offset_free, pair_id)
    npairs = collections.Counter()
    for (ik, solv), recs in groups.items():
        if len(recs) < 2:
            continue
        for (ra, sa, aa, ya, la), (rb, sb, ab, yb, lb) in itertools.combinations(recs[:6], 2):
            ma, mb = Chem.MolFromSmiles(sa), Chem.MolFromSmiles(sb)
            if ma is None or mb is None:
                continue
            npairs["considered"] += 1
            avg_a, sca = sym_avg(ma, aa, ya)
            avg_b, scb = sym_avg(mb, ab, yb)
            match = mb.GetSubstructMatch(ma, useChirality=False)
            if not match:
                npairs["no_isomorphism"] += 1
                continue
            d, cls, vals_a, vals_b = [], [], [], []
            seen = set()
            for i_a, i_b in enumerate(match):
                at = ma.GetAtomWithIdx(i_a)
                if at.GetSymbol() != "C":
                    continue
                ka, kb = sca[i_a], scb[i_b]
                if (ka, kb) in seen or ka not in avg_a or kb not in avg_b:
                    continue
                seen.add((ka, kb))
                d.append(avg_a[ka] - avg_b[kb])
                vals_a.append(avg_a[ka])
                vals_b.append(avg_b[kb])
                cls.append(carbon_class(at))
            if len(d) < 3:
                continue
            d = np.array(d)
            if np.all(np.abs(d) < 0.005):
                npairs["identical_copies"] += 1
                continue
            same = (la == lb)
            npairs["independent_pairs_same_stereo" if same else "independent_pairs_diff_stereo"] += 1
            off = float(np.median(d))
            pid = f"{ra}|{rb}"
            # assignment-free variant: sort values within each fine class (removes swaps)
            dsort = np.zeros_like(d)
            ya_c = collections.defaultdict(list)
            yb_c = collections.defaultdict(list)
            for k, c in enumerate(cls):
                ya_c[c].append(vals_a[k])
                yb_c[c].append(vals_b[k])
            for c in ya_c:
                idx = [k for k, cc in enumerate(cls) if cc == c]
                for k, x, y in zip(idx, sorted(ya_c[c]), sorted(yb_c[c])):
                    dsort[k] = x - y
            for x, xs, c in zip(d, dsort, cls):
                rows.append((solv, c, float(x), float(x - off), pid, off, same, float(xs)))
    res = {"pairs": dict(npairs), "by_solvent_class": {}, "by_class": {}, "by_coarse": {}, "overall": {}}

    def stat(sel):
        if not sel:
            return {}
        ds = np.abs(np.array([r[7] for r in sel]))
        d = np.array([r[2] for r in sel])
        dof = np.array([r[3] for r in sel])
        offs = np.array(list({r[4]: r[5] for r in sel}.values()))
        ad, adof = np.abs(d), np.abs(dof)
        return {"n_atoms": int(len(d)), "n_pairs": int(len({r[4] for r in sel})),
                "replicate_mae": float(ad.mean()), "replicate_median": float(np.median(ad)),
                "floor_mae": float(ad.mean() / np.sqrt(2)),
                "floor_mae_offset_free": float(adof.mean() / np.sqrt(2)),
                "frac_gt_1ppm": float((ad > 1).mean()), "p95_abs": float(np.percentile(ad, 95)),
                "median_abs_pair_offset": float(np.median(np.abs(offs))),
                "floor_mae_assignment_free": float(ds.mean() / np.sqrt(2)),
                "p95_abs_assignment_free": float(np.percentile(ds, 95))}

    res["overall"] = stat(rows)
    res["same_stereo"] = stat([r for r in rows if r[6]])
    res["diastereomer_pairs"] = stat([r for r in rows if not r[6]])
    res["same_stereo_by_coarse"] = {c: stat([r for r in rows if r[6] and COARSE_OF.get(r[1]) == c])
                                    for c in sorted(set(COARSE_OF.values()))}
    for c in sorted({r[1] for r in rows}):
        sel = [r for r in rows if r[1] == c]
        if len(sel) >= 20:
            res["by_class"][c] = stat(sel)
    for c in sorted(set(COARSE_OF.values())):
        sel = [r for r in rows if COARSE_OF.get(r[1]) == c]
        if len(sel) >= 20:
            res["by_coarse"][c] = stat(sel)
    for s in sorted({r[0] for r in rows}):
        for c in sorted(set(COARSE_OF.values())):
            sel = [r for r in rows if r[0] == s and COARSE_OF.get(r[1]) == c]
            if len(sel) >= 20:
                res["by_solvent_class"][f"{s}|{c}"] = stat(sel)
    json.dump(res, open(out_path, "w"), indent=1)
    print(json.dumps({"pairs": res["pairs"], "same_stereo": res["same_stereo"],
                      "diastereomer_pairs": res["diastereomer_pairs"]}, indent=1))
    for c, v in res["by_coarse"].items():
        print(c, v["n_atoms"], round(v["floor_mae"], 3), round(v["floor_mae_offset_free"], 3), round(v["p95_abs"], 2))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
