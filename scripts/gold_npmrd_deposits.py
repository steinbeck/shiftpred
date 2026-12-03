#!/usr/bin/env python3
"""Gold-set builder, NP-MRD depositions (Sheldon; public data): deposited atom assignment tables +
raw Bruker FIDs of the depositor's 13C (and 1H, HSQC) experiments.

Assignment tables (`<sub>_<NP>_<spec>_assignmenttable.txt`, rows `element,atom,shift,mult,J`) use
1-based atom numbers of the NP-MRD structure SDF (as for the literature tables, E-001); every
assigned atom must be a carbon there. Shifts are re-derived from the raw FID (verified pipeline),
matched after one global offset, SNR recorded; H counts checked against a processed HSQC (pdata 2rr)
when the deposit contains one. Output data/gold_npmrd/atoms.tsv (copied to ponder bench/gold/).
"""
import collections
import glob
import io
import os
import re
import subprocess
import sys
import zipfile

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.chem import canonical_order  # noqa: E402
from shiftpred.gold.sample import classify_experiment, hsqc_crosspeaks, protonated_check, referenced_13c  # noqa: E402

P = "/mnt/raid_drive/chris/shiftprediction-private"
R = f"{P}/raw/npmrd"
D = f"{R}/deposits"
OUT = f"{P}/data/gold_npmrd"
TOL, MIN_SNR = 0.20, 5.0


def unpack(zpath, dest):
    os.makedirs(dest, exist_ok=True)
    subprocess.run(["7z", "x", "-y", f"-o{dest}", zpath], capture_output=True)
    return dest


def bruker_dirs(root):
    return sorted({os.path.dirname(a) for a in glob.glob(f"{root}/**/acqus", recursive=True)})


def main():
    os.makedirs(OUT, exist_ok=True)
    z = zipfile.ZipFile(f"{R}/assignment_tables.zip")
    tables = {}
    for n in z.namelist():
        m = re.match(r"(\d+)_(NP\d+)_(\d+)_assignmenttable\.txt$", n)
        if m:
            rows = []
            for line in z.open(n).read().decode(errors="replace").splitlines():
                f = line.split(",")
                if len(f) >= 3 and f[0] == "C" and f[2].strip():
                    try:
                        rows.append((int(f[1]) - 1, float(f[2])))
                    except ValueError:
                        pass
            if len(rows) >= 3:
                tables[m.group(2)] = rows
    sdf = {}
    for zp in sorted(glob.glob(f"{R}/structures_*.zip")):
        zz = zipfile.ZipFile(zp)
        buf = []
        for line in io.TextIOWrapper(zz.open(zz.namelist()[0]), errors="replace"):
            buf.append(line)
            if line.startswith("$$$$"):
                t = "".join(buf)
                buf = []
                m = re.search(r"> <DATABASE_ID>\s*\n(NP\d+)", t)
                if m and m.group(1) in tables:
                    sdf[m.group(1)] = t
    out = open(f"{OUT}/atoms.tsv", "w")
    cols = ["np", "smiles", "atom", "n_h", "deposited", "raw_solvent", "raw_unified", "snr", "match_dev", "hsqc", "gold", "solvent"]
    out.write("\t".join(cols) + "\n")
    st = collections.Counter()
    for npid, rows in sorted(tables.items()):
        zips = glob.glob(f"{D}/{npid}_*.zip")
        if not zips or npid not in sdf:
            continue
        exps = collections.defaultdict(list)
        for zp in zips:
            for d in bruker_dirs(unpack(zp, zp[:-4])):
                k = classify_experiment(d)
                if k:
                    exps[k].append(d)
        if not exps.get("13C"):
            st["no_bruker_13C"] += 1
            continue
        mh = Chem.MolFromMolBlock(sdf[npid], removeHs=False)
        if mh is None:
            continue
        heavy = {}
        k = 0
        for a in mh.GetAtoms():
            if a.GetAtomicNum() > 1:
                heavy[a.GetIdx()] = k
                k += 1
        if any(i not in heavy or mh.GetAtomWithIdx(i).GetSymbol() != "C" for i, _ in rows):
            st["index_mismatch"] += 1
            continue
        mol = Chem.RemoveHs(mh)
        smi, order = canonical_order(mol)
        new_of = {old: j for j, old in enumerate(order)}
        try:
            ref = referenced_13c(exps["13C"][0], (exps.get("1H") or [None])[0], snr=3.0)
        except Exception:  # noqa: BLE001
            st["processing_failed"] += 1
            continue
        scale = "solvent" if ref.nu_solvent else "unified"
        nu = ref.nu_solvent if scale == "solvent" else ref.nu_unified
        if nu is None:
            st["no_reference"] += 1
            continue
        peaks = [((f - nu) / nu * 1e6, s) for f, s in ref.peaks_hz]
        arr = np.array([p for p, _ in peaks])
        dep = [y for _, y in rows]
        off = 0.0
        for tol in (2.0, 0.6, 0.25):
            d = [arr[np.argmin(np.abs(arr - (x + off)))] - (x + off) for x in dep]
            d = [x for x in d if abs(x) <= tol]
            if d:
                off += float(np.median(d))
        hpk = None
        for kk in ("HSQCED", "HSQC"):
            if exps.get(kk):
                hpk = hsqc_crosspeaks(exps[kk][0])
                edited = kk == "HSQCED"
                if hpk:
                    break
        us = ref.offset_unified_minus_solvent
        ngold = 0
        for i, y in rows:
            a = new_of[heavy[i]]
            nh = mol.GetAtomWithIdx(heavy[i]).GetTotalNumHs()
            x = y + off
            j = int(np.argmin(np.abs(arr - x)))
            rec = {c: "" for c in cols}
            rec.update(np=npid, smiles=smi, atom=a, n_h=nh, deposited=y, solvent=ref.solvent or "")
            if abs(arr[j] - x) <= TOL:
                v, snr = float(arr[j]), peaks[j][1]
                rec.update(snr=f"{snr:.1f}", match_dev=f"{arr[j] - x:.3f}")
                rec["raw_solvent" if scale == "solvent" else "raw_unified"] = f"{v:.3f}"
                if scale == "solvent" and us is not None:
                    rec["raw_unified"] = f"{v + us:.3f}"
                rec["hsqc"] = protonated_check(v, nh, hpk, edited, tol_c=0.5) if hpk else "na"
                rec["gold"] = "1" if snr >= MIN_SNR and rec["hsqc"] != "fail" else "0"
                ngold += rec["gold"] == "1"
            else:
                rec["gold"] = "0"
            out.write("\t".join(str(rec[c]) for c in cols) + "\n")
        st["processed"] += 1
        st["with_hsqc"] += bool(hpk)
        print(npid, len(rows), ngold, ref.solvent, bool(hpk), flush=True)
    print(dict(st))


if __name__ == "__main__":
    main()
