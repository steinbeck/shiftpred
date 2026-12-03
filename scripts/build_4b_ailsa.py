#!/usr/bin/env python3
"""Discrimination referee 4b, AILSA part: real LSD candidate sets of the solved benchmark cases.

Run on ponder only (reads the answer key). Inputs:
  data/ailsa_cands/<CASE>/<iteration>.smi   candidate sets regenerated from the runs' own LSD files
                                            (scripts/ailsa_candidate_sets.py on Sheldon; no labels)
  data/ailsa_cands_lsd/<CASE>/<iteration>.lsd  the matching LSD input files (observed data)
  bench/ailsa/truth.tsv                     answer key
Per case, the latest iteration whose candidate set contains the true constitution (first InChIKey
block) and has >= 2 distinct constitutions is used. Observed data = the LSD file's carbon atoms:
(SHIX shift, H count from MULT). Sets larger than MAX_CAND keep the truth plus a deterministic
random sample of decoys.
Output: bench/4b/ailsa_cases.jsonl
"""
import glob
import gzip
import hashlib
import json
import os
import random
import re
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
PRIV = os.path.expanduser("~/shiftprediction-private")
MAX_CAND = 2000


NUM = r"[-+]?\d+(?:\.\d+)?"


def parse_lsd(path):
    """Carbon (shift, H count) list of an LSD file: SHIX first, else the first plausible number in
    the MULT comment (the convention AILSA's agents use; same rule as AILSA's assign.py)."""
    mult, shix = {}, {}
    for raw in open(path, errors="replace"):
        line, _, comment = raw.partition(";")
        t = line.split()
        if not t:
            continue
        kw = t[0].upper()
        try:
            if kw == "MULT" and len(t) >= 5:
                mult[int(t[1])] = (t[2], int(t[3]), int(t[4]), comment)
            elif kw == "SHIX" and len(t) >= 3:
                shix[int(t[1])] = float(t[2])
        except ValueError:
            continue
    peaks = []
    for i in sorted(mult):
        el, hyb, nh, comment = mult[i]
        if el.upper() != "C":
            continue
        if i in shix:
            peaks.append((shix[i], nh))
        else:
            m = re.match(r"\s*(" + NUM + r")", comment)
            if m and 0.0 <= float(m.group(1)) <= 240.0:
                peaks.append((float(m.group(1)), nh))
    ncarb = sum(1 for v in mult.values() if v[0].upper() == "C")
    if len(peaks) < ncarb:
        return [], ncarb  # incomplete observed list: not usable for discrimination
    return peaks, ncarb


def ik1_of(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        m = Chem.MolFromSmiles(smi, sanitize=False)
        if m is None:
            return None, None
        try:
            m.UpdatePropertyCache(strict=False)
            Chem.SanitizeMol(m, Chem.SanitizeFlags.SANITIZE_ALL ^ Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        except Exception:  # noqa: BLE001
            return None, None
    try:
        return Chem.MolToInchiKey(m).split("-")[0], Chem.MolToSmiles(m)
    except Exception:  # noqa: BLE001
        return None, None


def main():
    truth = {}
    for line in open(f"{PRIV}/bench/ailsa/truth.tsv"):
        f = line.rstrip("\n").split("\t")
        if f[0].startswith("CASE") and f[3] not in ("-", ""):
            truth[f[0]] = (f[1], f[3].split("-")[0])
    os.makedirs(f"{PRIV}/bench/4b", exist_ok=True)
    out = open(f"{PRIV}/bench/4b/ailsa_cases.jsonl", "w")
    stats = {"cases_with_sets": 0, "used": 0, "no_truth_in_any_set": 0, "no_lsd_peaks": 0, "capped": 0}
    for cdir in sorted(glob.glob(f"{PRIV}/data/ailsa_cands/CASE*")):
        case = os.path.basename(cdir)
        if case not in truth:
            continue
        stats["cases_with_sets"] += 1
        t_smi, t_ik1 = truth[case]
        chosen = None
        for smi_file in sorted(glob.glob(f"{cdir}/*.smi"), reverse=True):
            cands = [l.strip() for l in open(smi_file) if l.strip()]
            if len(cands) < 2:
                continue
            seen = {}
            for s in cands:
                k, cs = ik1_of(s)
                if k and k not in seen:
                    seen[k] = cs
            if t_ik1 in seen and len(seen) >= 2:
                chosen = (smi_file, seen)
                break
        if not chosen:
            stats["no_truth_in_any_set"] += 1
            continue
        smi_file, seen = chosen
        it = os.path.basename(smi_file)[:-4]
        lsd = f"{PRIV}/data/ailsa_cands_lsd/{case}/{it}.lsd"
        peaks, ncarb = parse_lsd(lsd) if os.path.exists(lsd) else ([], 0)
        if len(peaks) < 3:
            stats["no_lsd_peaks"] += 1
            continue
        keys = sorted(seen)
        decoys = [k for k in keys if k != t_ik1]
        total = len(keys)
        if len(decoys) > MAX_CAND - 1:
            rnd = random.Random(int(hashlib.sha256(case.encode()).hexdigest()[:8], 16))
            decoys = rnd.sample(decoys, MAX_CAND - 1)
            stats["capped"] += 1
        cand_keys = sorted(decoys + [t_ik1])
        obj = {"case": case, "source": "ailsa_lsd", "iteration": it, "n_constitutions_total": total,
               "capped": total > MAX_CAND, "peaks": peaks, "n_carbons_lsd": ncarb,
               "candidates": [seen[k] for k in cand_keys], "truth_index": cand_keys.index(t_ik1),
               "solvent": None}
        out.write(json.dumps(obj) + "\n")
        stats["used"] += 1
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
