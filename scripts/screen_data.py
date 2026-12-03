#!/usr/bin/env python3
"""Criterion 3: screen training records for data errors using out-of-fold predictions.

Inputs: out-of-fold predictions (models/kfold_*/f*/preds_oof.tsv: rec_id atom y mu sigma) covering
the training split, the per-class residual scales (class_sigma.json of the dev model) and the records.
Per spectrum:
  offset   median residual (y - mu); flagged when |offset| >= 1.0 ppm and the residual spread after
           removing it is small (MAD <= 0.8 ppm) and >= 5 carbons -> referencing error;
  swap     pair (i, j) whose exchange of measured values lowers |r_i| + |r_j| by >= 4 ppm with both
           |r| >= 3 class sigmas -> swapped assignment;
  wrong    after offset removal, >= 30 % of carbons beyond 4 class sigmas, or spectrum MAE >= 5 ppm
           -> wrong structure or wholesale misassignment;
  outlier  single carbon beyond 6 class sigmas not explained by the above.
Writes data/quality/flags.tsv, data/quality/summary.json and a DFT arbitration list
(disputed records stratified by type + a random sample of unflagged records, fixed seed).
"""
import collections
import glob
import gzip
import json
import os
import random
import sys

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.chem import carbon_class  # noqa: E402


def main(oof_glob, class_sigma, records, outdir, n_random=30, n_per_type=15):
    os.makedirs(outdir, exist_ok=True)
    cs = json.load(open(class_sigma))
    res = collections.defaultdict(dict)
    for f in glob.glob(oof_glob):
        for line in open(f):
            if line.startswith("rec_id"):
                continue
            rid, a, y, mu, s = line.rstrip("\n").split("\t")
            res[rid][int(a)] = (float(y), float(mu))
    flags = {}
    stats = collections.Counter()
    meta = {}
    with gzip.open(records, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            if r["rec_id"] not in res:
                continue
            m = Chem.MolFromSmiles(r["smiles"])
            d = res[r["rec_id"]]
            atoms = sorted(d)
            y = np.array([d[a][0] for a in atoms])
            mu = np.array([d[a][1] for a in atoms])
            sc = np.array([cs.get(carbon_class(m.GetAtomWithIdx(a)), cs["_all"]) for a in atoms])
            rr = y - mu
            off = float(np.median(rr))
            r2 = rr - off
            mad = float(np.median(np.abs(r2 - np.median(r2))))
            types = []
            if len(atoms) >= 5 and abs(off) >= 1.0 and mad <= 0.8:
                types.append("offset")
            big = np.abs(r2) >= 3 * sc
            swaps = []
            idx = np.where(big)[0]
            for ii in range(len(idx)):
                for jj in range(ii + 1, len(idx)):
                    i, j = idx[ii], idx[jj]
                    gain = abs(r2[i]) + abs(r2[j]) - (abs(y[j] - off - mu[i]) + abs(y[i] - off - mu[j]))
                    if gain >= 4.0:
                        swaps.append((atoms[i], atoms[j], round(float(gain), 2)))
            if swaps:
                types.append("swap")
            frac_bad = float(np.mean(np.abs(r2) >= 4 * sc))
            mae_off = float(np.mean(np.abs(r2)))
            if frac_bad >= 0.3 or mae_off >= 5.0:
                types.append("wrong")
            if not types and np.any(np.abs(r2) >= 6 * sc):
                types.append("outlier")
            stats["spectra"] += 1
            stats["atoms"] += len(atoms)
            for t in types:
                stats[t] += 1
            if types:
                stats["flagged_any"] += 1
            flags[r["rec_id"]] = {"types": types, "offset": round(off, 3), "mad": round(mad, 3),
                                  "mae_after_offset": round(mae_off, 3), "frac_bad": round(frac_bad, 3),
                                  "swaps": swaps[:5], "n": len(atoms)}
            meta[r["rec_id"]] = (r["smiles"], r.get("solvent"), r["n_heavy"])
    with open(os.path.join(outdir, "flags.tsv"), "w") as fh:
        fh.write("rec_id\ttypes\toffset\tmad\tmae_after_offset\tfrac_bad\tn\tswaps\n")
        for rid, f in flags.items():
            fh.write(f"{rid}\t{','.join(f['types'])}\t{f['offset']}\t{f['mad']}\t{f['mae_after_offset']}\t"
                     f"{f['frac_bad']}\t{f['n']}\t{json.dumps(f['swaps'])}\n")
    # arbitration list: per type the most extreme cases among molecules small enough for DFT,
    # plus a random sample of unflagged spectra (fixed seed) as the control group
    rnd = random.Random(20261109)
    small = {rid for rid, (_, _, nh) in meta.items() if nh <= 22}
    arb = []
    for t, key in (("offset", lambda f: -abs(f["offset"])), ("swap", lambda f: -max(s[2] for s in f["swaps"])),
                   ("wrong", lambda f: -f["mae_after_offset"]), ("outlier", lambda f: -f["mae_after_offset"])):
        cand = sorted([rid for rid, f in flags.items() if t in f["types"] and rid in small], key=lambda r: key(flags[r]))
        arb += [(rid, t) for rid in cand[:n_per_type]]
    clean = sorted(rid for rid, f in flags.items() if not f["types"] and rid in small)
    arb += [(rid, "random_unflagged") for rid in rnd.sample(clean, min(n_random, len(clean)))]
    with open(os.path.join(outdir, "dft_arbitration.tsv"), "w") as fh:
        fh.write("rec_id\treason\tsmiles\tsolvent\n")
        for rid, t in arb:
            s, solv, _ = meta[rid]
            fh.write(f"{rid}\t{t}\t{s}\t{solv}\n")
    summary = dict(stats) | {"rates": {k: stats[k] / stats["spectra"] for k in ("offset", "swap", "wrong", "outlier", "flagged_any")},
                             "arbitration_list": collections.Counter(t for _, t in arb)}
    json.dump(summary, open(os.path.join(outdir, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:5])
