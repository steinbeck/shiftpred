#!/usr/bin/env python3
"""Physical noise floor from raw replicate measurements (Jena facility, Sheldon only).

Compounds matched to >= 2 different raw 13C experiments (different sample folders or dates) in the
same solvent: both FIDs are processed with the verified pipeline; each published line is matched to
its nearest raw peak in each spectrum (within 0.25 ppm after each spectrum's global offset), giving
pairs of raw values for the same carbon. Differences are reported on the unified scale and on the
13C-solvent scale, overall and per shift region (proxy for carbon class: <50 sp3, 50-100 sp3-X,
100-160 aromatic/olefinic, >160 C=X), raw and after removing each pair's median offset.
Sealed (2024+) papers are skipped. Output: data/jena/floor_replicates.json (numbers only).
"""
import collections
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.gold.sample import find_experiments, referenced_13c  # noqa: E402

IDX = "/mnt/raid_drive/chris/jena-nmr-arndt-index"
RAW = "/mnt/raid_drive/chris/jena-nmr-arndt"
OUT = "/mnt/raid_drive/chris/shiftprediction-private/data/jena"


def region(x):
    return "sp3" if x < 50 else ("sp3-X" if x < 100 else ("aromatic/olefinic" if x < 160 else "C=X"))


def main():
    pub, years = {}, {}
    for f in glob.glob(f"{IDX}/si-extraktion/*.json"):
        d = json.load(open(f))
        if isinstance(d, list) or "compounds" not in d:
            continue
        years[d["short"]] = d.get("year")
        for comp in d["compounds"]:
            for n in comp.get("nmr", []):
                if n.get("nucleus") == "13C" and n.get("shifts"):
                    pub[(d["short"], str(comp["id"]))] = sorted({s["ppm"] for s in n["shifts"] if s.get("ppm") is not None})
                    break
    rows = [r for r in csv.DictReader(open(f"{IDX}/abgleich/zuordnung.csv")) if r["stufe"] in ("belegt", "sicher")]
    groups = collections.defaultdict(list)
    for r in rows:
        if (years.get(r["paper"]) or 0) >= 2024:
            continue
        groups[(r["paper"], r["compound"])].append(r)
    diffs = []  # (scale, region, d, d_offset_free)
    n_pairs = 0
    for key, rr in groups.items():
        lst = pub.get(key)
        if not lst:
            continue
        uniq = {}
        for r in rr:
            uniq.setdefault((r["person"], r["sample"], r["expno"]), r)
        rr = list(uniq.values())
        if len(rr) < 2:
            continue
        spectra = []
        for r in rr[:3]:
            folder = f"{RAW}/{r['person']}/{r['sample']}"
            try:
                se = find_experiments(folder)
                ref = referenced_13c(f"{folder}/{r['expno']}", se.first("1H"), snr=5.0)
            except Exception:  # noqa: BLE001
                continue
            vals = {}
            for scale in ("unified", "solvent"):
                pk = ref.ppm(scale)
                if not pk:
                    continue
                arr = np.array(pk)
                off = 0.0
                for tol in (1.5, 0.5, 0.25):
                    d = [arr[np.argmin(np.abs(arr - (x + off)))] - (x + off) for x in lst]
                    d = [x for x in d if abs(x) <= tol]
                    if d:
                        off += float(np.median(d))
                m = {}
                for x in lst:
                    j = int(np.argmin(np.abs(arr - (x + off))))
                    if abs(arr[j] - (x + off)) <= 0.25:
                        m[x] = float(arr[j])
                vals[scale] = m
            spectra.append((ref.solvent, vals))
        for i in range(len(spectra)):
            for j in range(i + 1, len(spectra)):
                (sa, va), (sb, vb) = spectra[i], spectra[j]
                if sa != sb:
                    continue
                n_pairs += 1
                for scale in ("unified", "solvent"):
                    common = sorted(set(va.get(scale, {})) & set(vb.get(scale, {})))
                    if len(common) < 4:
                        continue
                    d = np.array([va[scale][x] - vb[scale][x] for x in common])
                    med = float(np.median(d))
                    for x, dd in zip(common, d):
                        diffs.append((scale, region(x), float(dd), float(dd - med)))
    res = {"n_pairs": n_pairs, "by_scale": {}}
    for scale in ("unified", "solvent"):
        sel = [x for x in diffs if x[0] == scale]
        if not sel:
            continue
        out = {}
        for reg in ["all", "sp3", "sp3-X", "aromatic/olefinic", "C=X"]:
            s2 = [x for x in sel if reg == "all" or x[1] == reg]
            if len(s2) < 10:
                continue
            d = np.abs(np.array([x[2] for x in s2]))
            dof = np.abs(np.array([x[3] for x in s2]))
            out[reg] = {"n": len(s2), "replicate_mae": float(d.mean()), "floor_mae": float(d.mean() / np.sqrt(2)),
                        "floor_mae_offset_free": float(dof.mean() / np.sqrt(2)), "p95_abs": float(np.percentile(d, 95))}
        res["by_scale"][scale] = out
    json.dump(res, open(f"{OUT}/floor_replicates.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
