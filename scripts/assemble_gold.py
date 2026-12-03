#!/usr/bin/env python3
"""Assemble the gold set (ponder) from the per-source builders into one table.

Inclusion rule (D-005): a compound enters the gold set when >= 60 % of its carbon rows and at least
5 carbons are gold-verified (re-derived from the raw FID, SNR >= 5, H count not contradicted by
DEPT-135/HSQC). Only verified atoms are scored.

Output bench/gold/gold_atoms.tsv:
  gold_id source smiles(canonical) atom(canonical index) solvent shift_solvent shift_unified n_h
and bench/gold/gold_compounds.tsv (gold_id, source, smiles, ik1, n_carbons, n_gold, solvent).
Also writes bench/exclusions/gold.ik1.
"""
import collections
import csv
import os
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.chem import canonical_order, ik1  # noqa: E402
from shiftpred.gold.process import canonical_solvent  # noqa: E402

PRIV = os.path.expanduser("~/shiftprediction-private")
MIN_FRAC, MIN_N = 0.6, 5


def ailsa():
    rows = list(csv.DictReader(open(f"{PRIV}/bench/gold/ailsa_atoms.tsv"), delimiter="\t"))
    by = collections.defaultdict(list)
    for r in rows:
        by[r["case"]].append(r)
    for case, rr in by.items():
        smi_m = rr[0]["smiles_atommapped"]
        mol = Chem.MolFromSmiles(smi_m)
        if mol is None:
            continue
        mapno = {a.GetAtomMapNum(): a.GetIdx() for a in mol.GetAtoms()}
        for a in mol.GetAtoms():
            a.SetAtomMapNum(0)
        mol = Chem.MolFromSmiles(Chem.MolToSmiles(mol))  # clean, map-free
        mol0 = Chem.MolFromSmiles(smi_m)
        for a in mol0.GetAtoms():
            a.SetAtomMapNum(0)
        smi, order = canonical_order(mol0)
        new_of = {old: k for k, old in enumerate(order)}
        ncarb = sum(1 for a in mol0.GetAtoms() if a.GetSymbol() == "C")
        gold = [r for r in rr if r["gold"] == "1"]
        atoms = []
        for r in gold:
            old = mapno.get(int(r["atom_idx"]))
            if old is None:
                continue
            atoms.append((new_of[old], r["raw_solvent"], r["raw_unified"], r["n_h"]))
        yield {"gold_id": f"ailsa:{case}", "source": "ailsa", "smiles": smi,
               "ik1": ik1(Chem.MolToInchiKey(mol0)), "n_carbons": ncarb, "atoms": atoms,
               "n_rows": len(rr), "solvent": canonical_solvent(rr[0]["solvent"]) or rr[0]["solvent"],
               "contradictions": contradictions(rr)}


def contradictions(rows):
    """Carbons whose deposited H count / assignment is contradicted by DEPT-135, DEPT-90 or HSQC.

    One contradiction rejects the whole compound (D-012): an assignment swap or a structure that is
    not the measured species always involves more than the one carbon that happens to be detected.
    """
    return sum(any(r.get(k) == "fail" for k in ("dept", "dept90", "hsqc")) for r in rows)


def carbonyl_violations(smi, atoms):
    """Gold carbons that are C=O in the given structure but resonate where no such carbonyl can
    (aldehyde/ketone < 160 ppm, acid/ester/amide/carbonate < 140 ppm): the drawn constitution is not
    the measured species (hydrate, hemiacetal or ring form of a reducing sugar, wrong structure file).
    Bounds lie well below every real carbonyl (vinylogous esters/amides such as 4-quinolones or
    flavones ~175, carbamates ~153) and well above hydrate/hemiacetal carbons (90-110 ppm); textbook
    windows, not fitted to any data (D-012)."""
    mol = Chem.MolFromSmiles(smi)
    bad = 0
    for atom, s_solv, s_uni, _ in atoms:
        y = s_solv or s_uni
        if not y:
            continue
        a = mol.GetAtomWithIdx(int(atom))
        dbl_o = any(b.GetBondType() == Chem.BondType.DOUBLE and b.GetOtherAtom(a).GetSymbol() == "O"
                    for b in a.GetBonds())
        if not dbl_o or a.GetIsAromatic():
            continue
        hetero_single = sum(1 for b in a.GetBonds() if b.GetBondType() == Chem.BondType.SINGLE
                            and b.GetOtherAtom(a).GetSymbol() in ("O", "N", "S"))
        lo = 140.0 if hetero_single else 160.0
        bad += float(y) < lo
    return bad


def bmrb():
    path = f"{PRIV}/bench/gold/bmrb_atoms.tsv"
    if not os.path.exists(path):
        return
    rows = list(csv.DictReader(open(path), delimiter="\t"))
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["bmse"], r.get("set", ""))].append(r)
    done = set()
    for (bmse, aset), rr in sorted(by.items()):
        if bmse in done:  # one assignment set per entry (the first that qualifies)
            continue
        smi = rr[0]["smiles"]
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        atoms = [(int(r["atom"]), r["raw_solvent"], r["raw_unified"], r["n_h"]) for r in rr if r["gold"] == "1"]
        c = {"gold_id": f"bmrb:{bmse}", "source": "bmrb", "smiles": smi, "ik1": ik1(Chem.MolToInchiKey(mol)),
             "n_carbons": sum(1 for a in mol.GetAtoms() if a.GetSymbol() == "C"), "atoms": atoms,
             "n_rows": len(rr), "solvent": canonical_solvent(rr[0]["solvent"]) or rr[0]["solvent"],
             "contradictions": contradictions(rr)}
        if len(atoms) >= MIN_N and len(atoms) >= MIN_FRAC * len(rr):
            done.add(bmse)
        yield c


def main():
    # Compounds seen in any training input of the shipped models (assigned training/validation
    # records, NMRexp aux spectra, distillation corpus) are never gold: bench/seen/*.ik1.
    import glob

    seen = {}
    for f in sorted(glob.glob(f"{PRIV}/bench/seen/*.ik1")):
        seen[os.path.basename(f)] = {l.strip() for l in open(f) if l.strip()}
    print("seen lists", {k: len(v) for k, v in seen.items()})
    out_a = open(f"{PRIV}/bench/gold/gold_atoms.tsv", "w")
    out_c = open(f"{PRIV}/bench/gold/gold_compounds.tsv", "w")
    out_a.write("gold_id\tsource\tsmiles\tatom\tsolvent\tshift_solvent\tshift_unified\tn_h\n")
    out_c.write("gold_id\tsource\tsmiles\tik1\tn_carbons\tn_gold\tsolvent\n")
    n = collections.Counter()
    ik = set()
    seen_ik1 = set()
    for src in (ailsa, bmrb):
        for c in src():
            n[c["source"] + "_seen"] += 1
            # criterion 2: gold shifts are on the IUPAC unified scale; an atom without a unified value
            # (1H reference line not found) is not gold
            nb = len(c["atoms"])
            c["atoms"] = [a for a in c["atoms"] if a[2] not in ("", None)]
            n["atoms_without_unified_value"] += nb - len(c["atoms"])
            if len(c["atoms"]) < MIN_N or len(c["atoms"]) < MIN_FRAC * c["n_rows"]:
                continue
            if c["contradictions"]:
                n[c["source"] + "_rejected_contradiction"] += 1
                continue
            if carbonyl_violations(c["smiles"], c["atoms"]):
                n[c["source"] + "_rejected_carbonyl_window"] += 1
                continue
            hit = [k for k, v in seen.items() if c["ik1"] in v]
            if hit:
                n[c["source"] + "_seen_in_training:" + "+".join(hit)] += 1
                continue
            if c["ik1"] in seen_ik1:  # one gold entry per constitution
                n[c["source"] + "_duplicate_constitution"] += 1
                continue
            seen_ik1.add(c["ik1"])
            n[c["source"]] += 1
            ik.add(c["ik1"])
            out_c.write(f"{c['gold_id']}\t{c['source']}\t{c['smiles']}\t{c['ik1']}\t{c['n_carbons']}\t"
                        f"{len(c['atoms'])}\t{c['solvent']}\n")
            for atom, s_solv, s_uni, nh in c["atoms"]:
                out_a.write(f"{c['gold_id']}\t{c['source']}\t{c['smiles']}\t{atom}\t{c['solvent']}\t{s_solv}\t{s_uni}\t{nh}\n")
    os.makedirs(f"{PRIV}/bench/exclusions", exist_ok=True)
    open(f"{PRIV}/bench/exclusions/gold.ik1", "w").write("\n".join(sorted(ik)) + "\n")
    print(dict(n))


if __name__ == "__main__":
    main()
