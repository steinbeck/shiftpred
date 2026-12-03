#!/usr/bin/env python3
"""Experiment E-001: which NP-MRD peak-list formats hold measured (literature) 13C shifts?

For every NP-MRD 1D peak-list file with per-atom 13C values, the format family is recorded
(header line). Molecules that also have a *measured* nmrshiftdb2 13C spectrum (same full
InChIKey) are compared atom by atom after mapping the two structures onto each other.
Measured-vs-measured duplicates of one compound agree to a few tenths of a ppm; predictions
disagree by 1-2 ppm with heavy tails. The per-format statistics decide which families are
admissible as training data.

Run on Sheldon (public data only):
  python -I scripts/npmrd_format_check.py RAW_NPMRD_DIR NSDB_SD OUT_JSON
"""
import collections
import glob
import io
import json
import re
import sys
import zipfile

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, __file__.rsplit("/scripts/", 1)[0] + "/src")
from shiftpred.data.nmrshiftdb2_sd import is_calculated, iter_records  # noqa: E402


def family(first_line: str) -> str:
    if first_line.startswith("atom_id\tatom_symbol"):
        return "tabA"
    if first_line.startswith("atom_id\tsymbol"):
        return "tabB"
    if first_line.startswith("#rdkit"):
        return "rdkit"
    if re.match(r"^[A-Z][a-z]?,\d+,", first_line):
        return "comma"
    return "other"


def parse_rows(text: str, fam: str):
    rows = []
    for line in text.splitlines():
        if fam == "comma":
            f = line.split(",")
        else:
            f = line.split("\t")
        if len(f) < 3:
            continue
        try:
            idx = int(f[0])
            shift = float(f[2])
        except ValueError:
            continue
        rows.append((idx, f[1].strip(), shift))
    return rows


def load_sdf_structures(raw):
    mols = {}
    for zp in sorted(glob.glob(f"{raw}/structures_*.zip")):
        z = zipfile.ZipFile(zp)
        fh = io.TextIOWrapper(z.open(z.namelist()[0]), errors="replace")
        buf = []
        for line in fh:
            buf.append(line)
            if line.startswith("$$$$"):
                txt = "".join(buf)
                buf = []
                m = re.search(r"> <DATABASE_ID>\s*\n(NP\d+)", txt)
                if m:
                    mols[m.group(1)] = txt
    return mols


def main(raw, sd_path, out):
    # 1. nmrshiftdb2 measured 13C by full InChIKey -> list of (heavy mol, {atom: shift})
    nsdb = collections.defaultdict(list)
    for rec in iter_records(sd_path):
        specs = [s for s in rec.spectra if s.nucleus == "13C" and not is_calculated(s)]
        if not specs or not rec.inchikey:
            continue
        mol = Chem.MolFromMolBlock(rec.molblock)
        if mol is None:
            continue
        for s in specs:
            d = collections.defaultdict(list)
            for shift, _, a in s.signals:
                d[a].append(shift)
            nsdb[rec.inchikey].append((mol, {a: float(np.mean(v)) for a, v in d.items()}))
    print("nsdb measured keys", len(nsdb), file=sys.stderr)

    sdf = load_sdf_structures(raw)
    print("npmrd structures", len(sdf), file=sys.stderr)

    stats = collections.defaultdict(lambda: {"files13c": 0, "elem_mismatch": 0, "overlap_mols": 0,
                                             "diffs": [], "ids": []})
    for zp in sorted(glob.glob(f"{raw}/NP-MRD_nmr_peak_lists_*.zip")):
        z = zipfile.ZipFile(zp)
        for n in z.namelist():
            m = re.search(r"(NP\d+)_nmroned_(\d+)_(\d+)\.(txt|csv)$", n)
            if not m:
                continue
            text = z.open(n).read().decode(errors="replace")
            first = text.splitlines()[0] if text else ""
            fam = family(first)
            if fam == "other":
                continue
            rows = [r for r in parse_rows(text, fam) if r[1] == "C"]
            if len(rows) < 3:
                continue
            st = stats[fam]
            st["files13c"] += 1
            npid, sid = m.group(1), int(m.group(2))
            if fam == "comma" and sid % 20:
                continue  # predicted-looking family is huge: 5 % sample is enough
            molblock = sdf.get(npid)
            if molblock is None:
                continue
            mol_h = Chem.MolFromMolBlock(molblock, removeHs=False, sanitize=True)
            if mol_h is None:
                continue
            idx0 = [r[0] - 1 for r in rows] if fam != "rdkit" else [r[0] for r in rows]
            if any(i < 0 or i >= mol_h.GetNumAtoms() or mol_h.GetAtomWithIdx(i).GetSymbol() != "C"
                   for i in idx0):
                st["elem_mismatch"] += 1
                continue
            ik = Chem.MolToInchiKey(mol_h)
            if ik not in nsdb:
                continue
            st["overlap_mols"] += 1
            # map NP-MRD heavy atoms -> nmrshiftdb2 atoms
            heavy = Chem.RemoveHs(mol_h, sanitize=True)
            # RemoveHs keeps heavy-atom order; build old->new index map
            old2new = {}
            k = 0
            for a in mol_h.GetAtoms():
                if a.GetAtomicNum() > 1:
                    old2new[a.GetIdx()] = k
                    k += 1
            shifts_np = {old2new[i]: r[2] for i, r in zip(idx0, rows)}
            best = None
            for nmol, nshift in nsdb[ik]:
                match = nmol.GetSubstructMatches(heavy, useChirality=False, uniquify=False, maxMatches=50)
                for mt in match:
                    d = [abs(shifts_np[a] - nshift[mt[a]]) for a in shifts_np if mt[a] in nshift]
                    if len(d) >= 3:
                        med = float(np.median(d))
                        if best is None or med < best[0]:
                            best = (med, d)
            if best:
                st["diffs"].extend(best[1])
                st["ids"].append(sid)
    res = {}
    for fam, st in stats.items():
        d = np.array(st["diffs"]) if st["diffs"] else np.array([np.nan])
        res[fam] = {
            "files_with_13C": st["files13c"], "element_mismatch": st["elem_mismatch"],
            "overlap_spectra": st["overlap_mols"], "atoms_compared": int(len(st["diffs"])),
            "median_abs_diff": float(np.nanmedian(d)), "mean_abs_diff": float(np.nanmean(d)),
            "frac_gt_1ppm": float(np.nanmean(d > 1.0)), "frac_gt_3ppm": float(np.nanmean(d > 3.0)),
            "id_range_overlap": [min(st["ids"]), max(st["ids"])] if st["ids"] else None,
        }
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main(*sys.argv[1:4])
