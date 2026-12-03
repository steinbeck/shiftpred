#!/usr/bin/env python3
"""Gold-set builder, BMRB part (ponder): deposited atom assignments, shifts re-derived from raw FIDs.

Inputs (from the BMRB harvest): bench/bmrb/entries.tsv (bmse, smiles, solvent, exp_1h, exp_13c,
exp_dept, exp_hsqc, ...) and bench/bmrb/atoms.tsv (bmse, atom_index into the RDKit heavy-atom
molecule of the structure file, n_h, shift_13c deposited, ambiguity_code); raw data under raw/bmrb/.
Per entry: process 13C (+1H) with the verified pipeline, reference on the unified scale (D2O:
Xi_DSS from the DSS 1H line if present, else HDO 4.79) and on the solvent scale (D2O: identical to
the DSS scale); match each deposited shift to a raw peak after one global offset; SNR; DEPT-135 or
HSQC H-count check (HSQC from pdata 2rr if present).
Output bench/gold/bmrb_atoms.tsv with the same gold rule as the AILSA builder (D-005).
"""
import csv
import os
import sys
import traceback
from collections import defaultdict

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.chem import canonical_order  # noqa: E402
from shiftpred.gold.process import canonical_solvent, noise_sd, process_1d  # noqa: E402
from shiftpred.gold.sample import dept_signs, hsqc_crosspeaks, protonated_check, referenced_13c  # noqa: E402

PRIV = os.path.expanduser("~/shiftprediction-private")
TOL, MIN_SNR = 0.20, 5.0


def solvent_candidates(e):
    out = []
    for name in (e.get("solvent", ""), e.get("acqus_solvent", "")):
        c = canonical_solvent(name or "")
        if c and c not in out:
            out.append(c)
    return out or [None]


def global_offset(arr, dep, span=4.0, step=0.01, tol=0.10):
    """One global offset deposited -> raw: the shift in [-span, span] that puts the most deposited
    values within tol of a raw peak (robust to the 2.66 ppm DSS/TMS convention difference and to
    solvent-line referencing), refined by the median deviation of the matched values."""
    arr = np.sort(np.asarray(arr))
    dep = np.asarray(dep)
    if not len(dep) or not len(arr):
        return 0.0
    best = (-1, 0.0)
    for o in np.arange(-span, span + step / 2, step):
        x = dep + o
        k = np.clip(np.searchsorted(arr, x), 1, len(arr) - 1)
        d = np.minimum(np.abs(arr[k] - x), np.abs(arr[k - 1] - x))
        n = int((d <= tol).sum())
        if n > best[0] or (n == best[0] and abs(o) < abs(best[1])):
            best = (n, float(o))
    off = best[1]
    d = [arr[np.argmin(np.abs(arr - (x + off)))] - (x + off) for x in dep]
    d = [x for x in d if abs(x) <= 0.25]
    return off + (float(np.median(d)) if d else 0.0)


def one_entry(args):
    bmse, e, rows = args
    try:
        return _one_entry(bmse, e, rows)
    except Exception:  # noqa: BLE001
        return bmse, [], "error: " + traceback.format_exc(limit=1).strip().splitlines()[-1][:200]


def _one_entry(bmse, e, rows):
    base = f"{PRIV}/raw/bmrb/{bmse}"
    c13 = os.path.join(base, e["exp_13c"])
    h1 = os.path.join(base, e["exp_1h"]) if e.get("exp_1h") else None
    dep = [float(r["shift_13c"]) for r in rows if r["shift_13c"]]
    # Solvent: the deposited (curated) solvent; the acquisition parameter SOLVENT is often a stale
    # console default ("Aceton" for D2O samples) and is used only if referencing with the deposited
    # solvent fails.
    tried = []
    for cand in solvent_candidates(e):
        ref = referenced_13c(c13, h1, snr=3.0, solvent=cand)
        scale = "solvent" if ref.nu_solvent else "unified"
        nu = ref.nu_solvent if scale == "solvent" else ref.nu_unified
        if nu is None:
            continue
        peaks = [((f - nu) / nu * 1e6, sn) for f, sn in ref.peaks_hz]
        if not peaks:
            continue
        arr = np.array([p for p, _ in peaks])
        off = global_offset(arr, dep)
        tried.append((cand, ref, scale, nu, peaks, arr, off))
        break
    if not tried:
        return bmse, [], "no reference"
    cand, ref, scale, nu, peaks, arr, off = tried[0]
    # atom_index refers to the RDKit molecule read from the entry's structure file (removeHs=True),
    # NOT to the SMILES parse (different atom order); read that molecule and verify element/H count.
    mol = Chem.MolFromMolFile(os.path.join(base, e["struct_file"]), removeHs=True)
    if mol is None:
        return bmse, [], "structure file unreadable"
    try:
        if mol.GetNumConformers() and mol.GetConformer().Is3D():
            Chem.AssignStereochemistryFrom3D(mol)
    except Exception:  # noqa: BLE001
        pass
    for r in rows:
        a = mol.GetAtomWithIdx(int(r["atom_index"]))
        if a.GetSymbol() != "C" or a.GetTotalNumHs() != int(r["n_h"]):
            return bmse, [], f"atom mapping check failed at {r['atom_index']}"
    smi, order = canonical_order(mol)
    new_of = {old: k for k, old in enumerate(order)}
    back = Chem.MolFromSmiles(smi)
    if back is None:
        return bmse, [], "canonical SMILES unparsable"
    for r in rows:
        b = back.GetAtomWithIdx(new_of[int(r["atom_index"])])
        if b.GetSymbol() != "C" or b.GetTotalNumHs() != int(r["n_h"]):
            return bmse, [], f"canonical renumbering check failed at {r['atom_index']}"
    def spec(key):
        if not e.get(key):
            return None
        sp = process_1d(os.path.join(base, e[key]))
        return (sp.ppm(nu), sp.data, noise_sd(sp.data))

    d135, d90 = spec("exp_dept"), spec("exp_dept90")
    hpk = hsqc_crosspeaks(os.path.join(base, e["exp_hsqc"])) if e.get("exp_hsqc") else None
    edited = e.get("hsqc_edited", "") == "yes" or (
        bool(e.get("exp_hsqc")) and "ed" in os.path.basename(e["exp_hsqc"]).lower())
    us = ref.offset_unified_minus_solvent
    out = []
    for r in rows:
        if not r["shift_13c"]:
            continue
        x = float(r["shift_13c"]) + off
        j = int(np.argmin(np.abs(arr - x)))
        dev = float(arr[j] - x)
        nh = int(r["n_h"])
        rec = {k: "" for k in COLS}
        rec.update(bmse=bmse, smiles=smi, atom=new_of[int(r["atom_index"])], n_h=nh, deposited=r["shift_13c"],
                   solvent=cand or "", set=r.get("assignment_set_id", ""), ref_offset=f"{off:.3f}",
                   phase=ref.notes[0] if ref.notes else "")
        if abs(dev) <= TOL:
            v, snr = float(arr[j]), peaks[j][1]
            rec.update(snr=f"{snr:.1f}", match_dev=f"{dev:.3f}")
            if scale == "solvent":
                rec["raw_solvent"] = f"{v:.3f}"
                rec["raw_unified"] = f"{v + us:.3f}" if us is not None else ""
            else:
                rec["raw_unified"] = f"{v:.3f}"
                rec["raw_solvent"] = f"{v:.3f}" if cand == "D2O" else ""
            rec["hsqc"] = protonated_check(v, nh, hpk, edited, tol_c=0.5) if hpk else "na"
            rec["_v"], rec["_snr"] = v, snr
            rec["_a135"] = line_at(d135, v) if d135 else None
            rec["_a90"] = line_at(d90, v) if d90 else None
        out.append(rec)
    flip = multiplicity_checks(out, d135, d90)
    nfail = 0
    for r in out:
        if r["hsqc"] == "fail" and r["dept"] == "ok" and r["dept90"] in ("ok", "na"):
            r["hsqc"] = "unclear"
        if r.get("_snr") is not None:
            fail = "fail" in (r["dept"], r["dept90"], r["hsqc"])
            nfail += fail
            r["gold"] = "1" if r["_snr"] >= MIN_SNR and not fail else "0"
        else:
            r["gold"] = "0"
        for k in ("_snr", "_v", "_a135", "_a90"):
            r.pop(k, None)
    return bmse, out, f"ok solvent={cand} scale={scale} off={off:.2f} dept_flip={flip} contradictions={nfail}"


WIN = 0.12


def line_at(dsp, v, win=WIN):
    """Amplitude of the dominant line within win ppm of v, in units of the spectrum's noise."""
    ppm, y, noise = dsp
    m = np.abs(ppm - v) <= win
    if not m.any():
        return 0.0
    seg = y[m]
    return float(seg[int(np.argmax(np.abs(seg)))]) / noise


def multiplicity_checks(out, d135, d90, snr=5.0, rel135=0.15, rel90=0.25):
    """Full multiplicity check from DEPT-135 (CH/CH3 up, CH2 down) and DEPT-90 (CH only).

    A line counts as present if it exceeds snr x noise AND a fraction of the median line height at
    the molecule's assigned positions of that class (quaternary residues and CH2/CH3 leak-through in
    DEPT-90 are small). DEPT-135 polarity is fixed globally from the relative signs of CH2 versus
    CH/CH3. A line where none is expected is a contradiction unless another assigned carbon of the
    molecule within the window explains it (overlap) -> 'unclear'. Sets r['dept'], r['dept90'].
    """
    m = [r for r in out if r.get("_snr") is not None]
    for r in out:
        r["dept"] = r["dept90"] = "" if r.get("_snr") is None else "na"
    flip = False
    if d135 is not None:
        prot = [abs(r["_a135"]) for r in m if int(r["n_h"]) > 0 and abs(r["_a135"]) >= snr]
        ref = float(np.median(prot)) if prot else 0.0
        pres = {id(r): abs(r["_a135"]) >= max(snr, rel135 * ref) for r in m}
        sgn = [(np.sign(r["_a135"]), int(r["n_h"])) for r in m if pres[id(r)] and int(r["n_h"]) > 0]
        if any(nh == 2 for _, nh in sgn) and any(nh in (1, 3) for _, nh in sgn):
            flip = np.mean([s == (-1 if nh == 2 else 1) for s, nh in sgn]) < 0.5
        for r in m:
            nh, s = int(r["n_h"]), np.sign(r["_a135"]) * (-1 if flip else 1)
            near = [q for q in m if q is not r and abs(q["_v"] - r["_v"]) <= WIN]
            if not pres[id(r)]:
                r["dept"] = "ok" if nh == 0 else "fail"
                continue
            want = 0 if nh == 0 else (-1 if nh == 2 else 1)
            if s == want:
                r["dept"] = "ok"
            else:
                expl = any((int(q["n_h"]) > 0) and ((-1 if int(q["n_h"]) == 2 else 1) == s) for q in near)
                r["dept"] = "unclear" if expl else "fail"
    if d90 is not None:
        chs = [abs(r["_a90"]) for r in m if int(r["n_h"]) == 1 and abs(r["_a90"]) >= snr]
        if chs:  # without any CH in the molecule the leak-through level is unknown: no DEPT-90 verdict
            ref = float(np.median(chs))
            for r in m:
                nh = int(r["n_h"])
                present = abs(r["_a90"]) >= max(snr, rel90 * ref)
                near = [q for q in m if q is not r and abs(q["_v"] - r["_v"]) <= WIN]
                if nh == 1:
                    r["dept90"] = "ok" if present else "fail"
                elif not present:
                    r["dept90"] = "ok"
                else:
                    r["dept90"] = "unclear" if any(int(q["n_h"]) == 1 for q in near) else "fail"
    return flip


def dept_sign_at(dsp, v, win=0.12, snr=5.0):
    """Sign (+1/-1) of the dominant DEPT-135 line within win ppm of v, 0 if none above snr."""
    ppm, y, noise = dsp
    m = np.abs(ppm - v) <= win
    if not m.any():
        return 0
    seg = y[m]
    a = seg[int(np.argmax(np.abs(seg)))]
    if abs(a) < snr * noise:
        return 0
    return 1 if a > 0 else -1


COLS = ["bmse", "smiles", "atom", "n_h", "deposited", "raw_solvent", "raw_unified", "snr", "match_dev",
        "dept", "dept90", "hsqc", "gold", "solvent", "set", "ref_offset", "phase"]


def main():
    from multiprocessing import Pool

    entries = {r["bmse"]: r for r in csv.DictReader(open(f"{PRIV}/bench/bmrb/entries.tsv"), delimiter="\t")}
    atoms = defaultdict(list)
    for r in csv.DictReader(open(f"{PRIV}/bench/bmrb/atoms.tsv"), delimiter="\t"):
        if r.get("unique_assignment", "yes") != "yes":
            continue  # ambiguous sets (anomers, tautomers, stereo-ambiguous) are not gold
        if r.get("assignment_set_id", "1") not in ("", "1"):
            continue  # one assignment set per entry
        atoms[r["bmse"]].append(r)
    jobs = [(b, e, atoms[b]) for b, e in sorted(entries.items()) if atoms.get(b) and e.get("exp_13c")]
    out = open(f"{PRIV}/bench/gold/bmrb_atoms.tsv", "w")
    out.write("\t".join(COLS) + "\n")
    log = open(f"{PRIV}/bench/gold/bmrb_entries_log.tsv", "w")
    n_ok = 0
    with Pool(int(os.environ.get("NPROC", "16"))) as pool:
        for bmse, recs, status in pool.imap(one_entry, jobs, chunksize=2):
            log.write(f"{bmse}\t{status}\n")
            for rec in recs:
                out.write("\t".join(str(rec[k]) for k in COLS) + "\n")
            n_ok += bool(recs)
    print("entries processed", n_ok, "of", len(jobs))


if __name__ == "__main__":
    main()
