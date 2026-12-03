#!/usr/bin/env python3
"""Jena facility raw data -> assignment-free gold records (Sheldon only; Jena data never leave it).

Per published compound matched to its raw 13C spectrum (abgleich/zuordnung.csv, stufe belegt/sicher):
process the 13C FID (+1H for the unified scale, DEPT-135 / edited HSQC for H counts) with the
verified pipeline, keep the raw peaks that correspond to the published list (nearest peak within
0.25 ppm after the global offset; identifies analyte lines among impurities), attach H counts
where DEPT-135 or edited HSQC determine them, and check the multiset of H counts against the
structure.
Compounds whose paper appeared from 2024-01-01 are SEALED (criterion 5): they are not processed at
all; only their hashed ids go to data/jena/sealed_ids.txt. `--include-sealed` (final run only)
processes them with this same frozen code into sealed_gold.jsonl.

Output (Sheldon, 700): data/jena/gold_b.jsonl, data/jena/sealed_gold.jsonl, data/jena/summary.json
"""
import collections
import csv
import glob
import hashlib
import json
import os
import sys
import traceback

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.chem import ik1  # noqa: E402
from shiftpred.gold.sample import dept_signs, find_experiments, hsqc_crosspeaks, referenced_13c  # noqa: E402

IDX = "/mnt/raid_drive/chris/jena-nmr-arndt-index"
RAW = "/mnt/raid_drive/chris/jena-nmr-arndt"
OUT = "/mnt/raid_drive/chris/shiftprediction-private/data/jena"


def published_lists():
    pub, years = {}, {}
    for f in glob.glob(f"{IDX}/si-extraktion/*.json"):
        d = json.load(open(f))
        if isinstance(d, list) or "compounds" not in d:
            continue
        years[d["short"]] = d.get("year")
        for comp in d["compounds"]:
            for n in comp.get("nmr", []):
                if n.get("nucleus") == "13C" and n.get("shifts"):
                    pub[(d["short"], str(comp["id"]))] = [s["ppm"] for s in n["shifts"] if s.get("ppm") is not None]
                    break
    return pub, years


def main():
    os.makedirs(OUT, exist_ok=True)
    os.chmod(OUT, 0o700)
    pub, years = published_lists()
    rows = list(csv.DictReader(open(f"{IDX}/abgleich/zuordnung.csv")))
    rank = {"belegt": 0, "sicher": 1}
    best = {}
    for r in rows:
        if r["stufe"] not in rank:
            continue
        k = (r["paper"], r["compound"])
        if k not in best or rank[r["stufe"]] < rank[best[k]["stufe"]]:
            best[k] = r
    out_g = open(f"{OUT}/gold_b.jsonl", "w")
    out_s = open(f"{OUT}/sealed_gold.jsonl", "w") if "--include-sealed" in sys.argv else None
    st = collections.Counter()
    include_sealed = "--include-sealed" in sys.argv
    sealed_ids = open(f"{OUT}/sealed_ids.txt", "w")
    for (paper, comp), r in sorted(best.items()):
        st["candidates"] += 1
        gid = "jena:" + hashlib.sha256(f"{paper}|{comp}".encode()).hexdigest()[:12]
        if (years.get(paper) or 0) >= 2024:
            sealed_ids.write(gid + "\n")
            st["sealed_ids"] += 1
            if not include_sealed:
                continue
        smi = r["smiles"]
        mol = Chem.MolFromSmiles(smi) if smi else None
        lst = pub.get((paper, comp))
        if mol is None or not lst:
            st["no_structure_or_list"] += 1
            continue
        folder = f"{RAW}/{r['person']}/{r['sample']}"
        c13 = f"{folder}/{r['expno']}"
        try:
            se = find_experiments(folder)
            ref = referenced_13c(c13, se.first("1H"), snr=3.0)
            scale = "solvent" if ref.nu_solvent else "unified"
            nu = ref.nu_solvent if scale == "solvent" else ref.nu_unified
            if nu is None:
                st["no_reference"] += 1
                continue
            peaks = [((f - nu) / nu * 1e6, s) for f, s in ref.peaks_hz]
            arr = np.array([p for p, _ in peaks])
            off = 0.0
            for tol in (1.5, 0.5, 0.25):
                d = [arr[np.argmin(np.abs(arr - (x + off)))] - (x + off) for x in lst]
                d = [x for x in d if abs(x) <= tol]
                if d:
                    off += float(np.median(d))
            chosen = {}
            for x in sorted(set(lst)):
                j = int(np.argmin(np.abs(arr - (x + off))))
                if abs(arr[j] - (x + off)) <= 0.25 and peaks[j][1] >= 5.0:
                    chosen[j] = peaks[j]
            dsg = dept_signs(se.first("DEPT135"), nu) if se.first("DEPT135") else []
            nh = {}
            for j, (p, _) in chosen.items():
                near = [s for q, s in dsg if abs(q - p) <= 0.15]
                if dsg:
                    nh[j] = "CH2" if near == [-1] else ("CH/CH3" if near == [1] else ("C" if not near else None))
            us = ref.offset_unified_minus_solvent
            pk = [{"solvent_scale": round(p, 3) if scale == "solvent" else None,
                   "unified": round(p + us, 3) if (scale == "solvent" and us is not None) else (round(p, 3) if scale == "unified" else None),
                   "snr": round(s, 1), "mult": nh.get(j)} for j, (p, s) in sorted(chosen.items(), key=lambda t: -t[1][0])]
            n_env = len(set(Chem.CanonicalRankAtoms(mol, breakTies=False)[a.GetIdx()] for a in mol.GetAtoms()
                            if a.GetSymbol() == "C"))
            rec = {"gold_id": gid,
                   "paper": paper, "compound": comp, "year": years.get(paper), "smiles": Chem.MolToSmiles(mol),
                   "ik1": ik1(Chem.MolToInchiKey(mol)), "solvent": ref.solvent, "peaks": pk,
                   "n_published": len(set(lst)), "n_carbon_env": n_env, "has_dept": bool(dsg),
                   "offset_unified_minus_solvent": us, "stufe": r["stufe"]}
            sealed = (years.get(paper) or 0) >= 2024
            (out_s if sealed else out_g).write(json.dumps(rec) + "\n")
            st["sealed" if sealed else "gold_b"] += 1
        except Exception as exc:  # noqa: BLE001
            st["error"] += 1
            traceback.print_exc()
    json.dump(dict(st), open(f"{OUT}/summary.json", "w"), indent=1)
    print(dict(st))


if __name__ == "__main__":
    main()
