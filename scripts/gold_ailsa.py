#!/usr/bin/env python3
"""Gold-set builder, AILSA part: re-derive per-atom 13C shifts from the raw FIDs.

Input (ponder, private): bench/ailsa/assignments.tsv — per-atom assignments of the solved AILSA
benchmark cases, obtained by enumerating every mapping of the LSD atoms onto the true structure
that satisfies the run's own HSQC/HMBC/COSY constraints (status unique/ambiguous).
Raw data: raw/case-data/<CASE>/<expno>.

Per case: process 1H and the 13C-type FID (13C, else APT/DEPTQ) with shiftpred.gold.process,
reference 13C on the unified scale (Xi from the 1H residual solvent line) and on the 13C-solvent
scale, match every assigned atom to a raw peak (after one global offset between the run's list
and the raw spectrum), record the peak SNR, check the H count against DEPT-135 and the
operator-processed (edited) HSQC.

Gold eligibility of an atom: matched within 0.20 ppm, SNR >= 5, no H-count check failed.
Output: bench/gold/ailsa_atoms.tsv, bench/gold/ailsa_cases.tsv
"""
import csv
import os
import sys
import traceback
from collections import Counter, defaultdict

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.gold.sample import (dept_signs, find_experiments, hsqc_crosspeaks,  # noqa: E402
                                   protonated_check, referenced_13c)

PRIV = os.path.expanduser("~/shiftprediction-private")
TOL = 0.20
DEPT_TOL = 0.15
MIN_SNR = 5.0


def nearest(peaks, x):
    """peaks: list of (ppm, snr). Returns (ppm, snr, dev) of the nearest peak."""
    if not peaks:
        return None, None, None
    arr = np.array([p for p, _ in peaks])
    i = int(np.argmin(np.abs(arr - x)))
    return float(arr[i]), float(peaks[i][1]), float(arr[i] - x)


def main():
    rows = list(csv.DictReader(open(f"{PRIV}/bench/ailsa/assignments.tsv"), delimiter="\t"))
    by_case = defaultdict(list)
    for r in rows:
        by_case[r["case"]].append(r)
    os.makedirs(f"{PRIV}/bench/gold", exist_ok=True)
    out_atoms = open(f"{PRIV}/bench/gold/ailsa_atoms.tsv", "w")
    out_cases = open(f"{PRIV}/bench/gold/ailsa_cases.tsv", "w")
    acols = ["case", "atom_idx", "n_h", "status", "symmetry_class", "lsd_shift", "lsd_alternatives",
             "raw_solvent", "raw_unified", "snr", "match_dev", "raw_alt_solvent", "raw_alt_unified",
             "dept", "hsqc", "gold", "smiles_atommapped", "solvent"]
    ccols = ["case", "solvent", "c13_exp", "c13_kind", "h1_exp", "dept_exp", "hsqc_exp", "hsqc_f1_res", "hmbc_exp",
             "nu_unified", "nu_solvent", "offset_unified_minus_solvent", "lsd_offset", "hsqc_offset",
             "ch2_sign", "n_atoms", "n_matched", "n_gold", "n_hcheck_fail", "notes"]
    out_atoms.write("\t".join(acols) + "\n")
    out_cases.write("\t".join(ccols) + "\n")
    for case in sorted(by_case, key=lambda c: int(c[4:])):
        atoms = by_case[case]
        folder = f"{PRIV}/raw/case-data/{case}"
        info = {k: "" for k in ccols}
        info.update(case=case, solvent=atoms[0]["solvent"], n_atoms=len(atoms))
        try:
            se = find_experiments(folder)
            kind = "13C"
            c13 = se.first("13C")
            if not c13:
                for alt in ("APT", "DEPTQ", "DEPT"):
                    if se.first(alt) and alt != "DEPT":
                        c13, kind = se.first(alt), alt
                        break
            hsqc_dir = se.first("HSQCED") or se.first("HSQC")
            info.update(c13_exp=os.path.basename(c13 or ""), c13_kind=kind if c13 else "",
                        h1_exp=os.path.basename(se.first("1H") or ""),
                        dept_exp=os.path.basename(se.first("DEPT135") or ""),
                        hsqc_exp=os.path.basename(hsqc_dir or ""),
                        hmbc_exp=os.path.basename(se.first("HMBC") or ""))
            if not c13:
                info["notes"] = "no 13C-type 1D experiment"
                out_cases.write("\t".join(str(info[k]) for k in ccols) + "\n")
                continue
            ref = referenced_13c(c13, se.first("1H"), snr=3.0, both_signs=(kind != "13C"))
            off_us = ref.offset_unified_minus_solvent
            info.update(nu_unified=ref.nu_unified or "", nu_solvent=ref.nu_solvent or "",
                        offset_unified_minus_solvent=round(off_us, 4) if off_us is not None else "")
            scale = "solvent" if ref.nu_solvent else "unified"
            nu = ref.nu_solvent if scale == "solvent" else ref.nu_unified
            if nu is None:
                info["notes"] = "; ".join(ref.notes + ["no reference"])
                out_cases.write("\t".join(str(info[k]) for k in ccols) + "\n")
                continue
            peaks = [((f - nu) / nu * 1e6, snr) for f, snr in ref.peaks_hz]
            strong = [p for p in peaks if p[1] >= MIN_SNR]
            lsd = [float(a["shift_13c"]) for a in atoms if a["shift_13c"]]
            off = 0.0
            for tol in (1.5, 0.5, 0.25):
                d = [nearest(strong, x + off)[2] for x in lsd]
                d = [x for x in d if x is not None and abs(x) <= tol]
                if d:
                    off += float(np.median(d))
            info["lsd_offset"] = round(off, 4)
            # DEPT-135 signs on the same reference
            dsigns = dept_signs(se.first("DEPT135"), nu) if se.first("DEPT135") else []
            # HSQC cross peaks (operator axes) and their offset to our 13C scale
            hpk = hsqc_crosspeaks(hsqc_dir) if hsqc_dir else None
            f1res = getattr(hsqc_crosspeaks, "last_f1_res", 0.0) if hpk else 0.0
            tol_c = max(0.4, 2.0 * f1res)
            edited = bool(se.first("HSQCED")) and hsqc_dir == se.first("HSQCED")
            ch2_sign, hoff = None, 0.0
            matched = {}
            for a in atoms:
                if a["shift_13c"]:
                    v, snr, dev = nearest(peaks, float(a["shift_13c"]) + off)
                    if v is not None and abs(dev) <= TOL:
                        matched[a["atom_idx"]] = (v, snr, dev)
            if hpk:
                prot = [(matched[a["atom_idx"]][0], int(a["n_h"])) for a in atoms
                        if a["atom_idx"] in matched and int(a["n_h"] or 0) > 0]
                dd = []
                for x, _ in prot:
                    near = [p[0] - x for p in hpk if abs(p[0] - x) <= max(1.0, 3 * f1res)]
                    if near:
                        dd.append(min(near, key=abs))
                hoff = float(np.median(dd)) if dd else 0.0
                if edited:
                    votes = Counter()
                    for x, nh in prot:
                        near = [p[2] for p in hpk if abs(p[0] - hoff - x) <= tol_c / 2]
                        if len(set(near)) == 1:
                            votes[near[0] if nh == 2 else -near[0]] += 1
                    ch2_sign = votes.most_common(1)[0][0] if votes else None
            info.update(hsqc_f1_res=round(f1res, 3), hsqc_offset=round(hoff, 4), ch2_sign=ch2_sign if ch2_sign is not None else "")
            ngold = nfail = 0
            for a in atoms:
                rec = {k: "" for k in acols}
                for k in ("case", "atom_idx", "n_h", "status", "symmetry_class", "smiles_atommapped", "solvent"):
                    rec[k] = a.get(k, "")
                rec["lsd_shift"] = a["shift_13c"]
                rec["lsd_alternatives"] = a["alternatives_13c"]
                if a["status"] == "ambiguous" and a["alternatives_13c"]:
                    au, as_ = [], []
                    for x in [float(t) for t in a["alternatives_13c"].split(";") if t]:
                        v, snr, dev = nearest(peaks, x + off)
                        if v is not None and abs(dev) <= TOL and snr >= MIN_SNR:
                            as_.append(v)
                            if off_us is not None:
                                au.append(v + off_us if scale == "solvent" else v)
                    rec["raw_alt_solvent"] = ";".join(f"{x:.3f}" for x in as_) if scale == "solvent" else ""
                    rec["raw_alt_unified"] = ";".join(f"{x:.3f}" for x in au)
                nh = int(a["n_h"] or 0)
                if a["atom_idx"] in matched:
                    v, snr, dev = matched[a["atom_idx"]]
                    rec["snr"] = f"{snr:.1f}"
                    rec["match_dev"] = f"{dev:.3f}"
                    if scale == "solvent":
                        rec["raw_solvent"] = f"{v:.3f}"
                        if off_us is not None:
                            rec["raw_unified"] = f"{v + off_us:.3f}"
                    else:
                        rec["raw_unified"] = f"{v:.3f}"
                    if dsigns:
                        near = [s for p, s in dsigns if abs(p - v) <= DEPT_TOL]
                        if nh == 0:
                            rec["dept"] = "ok" if not near else "unclear"
                        else:
                            want = -1 if nh == 2 else 1
                            rec["dept"] = "ok" if want in near else ("unclear" if near else "fail")
                    else:
                        rec["dept"] = "na"
                    if hpk:
                        shifted = [(p[0] - hoff, p[1], p[2], p[3]) for p in hpk]
                        rec["hsqc"] = protonated_check(v, nh, shifted, edited, tol_c=tol_c, ch2_sign=ch2_sign)
                        if rec["hsqc"] == "fail" and rec["dept"] == "ok":
                            rec["hsqc"] = "unclear"  # high-resolution DEPT-135 confirms; HSQC peak missed
                    else:
                        rec["hsqc"] = "na"
                    fail = rec["dept"] == "fail" or rec["hsqc"] == "fail"
                    nfail += fail
                    if snr >= MIN_SNR and not fail and rec["raw_solvent" if scale == "solvent" else "raw_unified"]:
                        rec["gold"] = "1"
                        ngold += 1
                    else:
                        rec["gold"] = "0"
                else:
                    rec["gold"] = "0"
                out_atoms.write("\t".join(str(rec[k]) for k in acols) + "\n")
            info.update(n_matched=len(matched), n_gold=ngold, n_hcheck_fail=nfail, notes="; ".join(ref.notes))
        except Exception as exc:  # noqa: BLE001
            info["notes"] = f"error: {exc}"[:200]
            traceback.print_exc()
        out_cases.write("\t".join(str(info[k]) for k in ccols) + "\n")
        out_cases.flush()
        out_atoms.flush()
        print(case, info["c13_kind"], info["n_gold"], "/", info["n_atoms"], info["offset_unified_minus_solvent"],
              info["ch2_sign"], info["notes"], flush=True)


if __name__ == "__main__":
    main()
