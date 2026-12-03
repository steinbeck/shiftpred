#!/usr/bin/env python3
"""NP-MRD literature-format 13C peak lists -> candidate training records (Sheldon; public data).

Families tabA (`atom_id\\tatom_symbol`) and tabB (`atom_id\\tsymbol`) with 1-based atom ids into the
NP-MRD structure SDF (E-001). Keeps C rows with numeric shifts whose atom is a carbon; drops spectra
whose constitution (InChIKey first block) is already in nmrshiftdb2 (E-001: copies), and exact
duplicate spectra. Solvent is not in the peak-list files and is left empty.
Output data/npmrd_records.jsonl.gz (same schema as nsdb_records) + summary on stdout.
"""
import collections, glob, gzip, io, json, os, re, sys, zipfile
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.chem import canonical_order, ik1  # noqa: E402
P = "/mnt/raid_drive/chris/shiftprediction-private"
R = f"{P}/raw/npmrd"
nsdb_ik1 = set()
with gzip.open(f"{P}/data/nsdb_records.jsonl.gz", "rt") as fh:
    for line in fh:
        nsdb_ik1.add(json.loads(line)["ik1"])
sdf = {}
for zp in sorted(glob.glob(f"{R}/structures_*.zip")):
    z = zipfile.ZipFile(zp)
    buf = []
    for line in io.TextIOWrapper(z.open(z.namelist()[0]), errors="replace"):
        buf.append(line)
        if line.startswith("$$$$"):
            t = "".join(buf); buf = []
            m = re.search(r"> <DATABASE_ID>\s*\n(NP\d+)", t)
            if m:
                sdf[m.group(1)] = t
st = collections.Counter(); seen = set()
out = gzip.open(f"{P}/data/npmrd_records.jsonl.gz", "wt")
for zp in sorted(glob.glob(f"{R}/NP-MRD_nmr_peak_lists_*.zip")):
    z = zipfile.ZipFile(zp)
    for n in z.namelist():
        m = re.search(r"(NP\d+)_nmroned_(\d+)_(\d+)\.txt$", n)
        if not m:
            continue
        text = z.open(n).read().decode(errors="replace")
        first = text.splitlines()[0] if text else ""
        fam = "tabA" if first.startswith("atom_id\tatom_symbol") else ("tabB" if first.startswith("atom_id\tsymbol") else None)
        if not fam:
            continue
        rows = []
        for line in text.splitlines()[1:]:
            f = line.split("\t")
            if len(f) >= 3 and f[1].strip() == "C":
                try:
                    rows.append((int(f[0]) - 1, float(f[2])))
                except ValueError:
                    pass
        if len(rows) < 3:
            continue
        st[fam + "_13c"] += 1
        mb = sdf.get(m.group(1))
        mol_h = Chem.MolFromMolBlock(mb, removeHs=False) if mb else None
        if mol_h is None:
            st["no_structure"] += 1; continue
        if any(i < 0 or i >= mol_h.GetNumAtoms() or mol_h.GetAtomWithIdx(i).GetSymbol() != "C" for i, _ in rows):
            st["element_mismatch"] += 1; continue
        heavy_of = {}
        k = 0
        for a in mol_h.GetAtoms():
            if a.GetAtomicNum() > 1:
                heavy_of[a.GetIdx()] = k; k += 1
        mol = Chem.RemoveHs(mol_h)
        ikey = Chem.MolToInchiKey(mol)
        if ik1(ikey) in nsdb_ik1:
            st["constitution_in_nmrshiftdb2"] += 1; continue
        smi, order = canonical_order(mol)
        new_of = {old: j for j, old in enumerate(order)}
        atoms = [new_of[heavy_of[i]] for i, _ in rows]
        shifts = [round(y, 3) for _, y in rows]
        key = (ikey, tuple(sorted(shifts)))
        if key in seen:
            st["duplicate_spectrum"] += 1; continue
        seen.add(key)
        out.write(json.dumps({"rec_id": f"npmrd:{m.group(2)}", "source": "np-mrd", "family": fam,
                              "licence": "CC BY-NC 4.0 (NP-MRD)", "np_id": m.group(1), "smiles": smi, "inchikey": ikey,
                              "ik1": ik1(ikey), "n_heavy": mol.GetNumAtoms(), "solvent": None, "atoms": atoms,
                              "shifts": shifts, "mults": [None] * len(atoms), "flags": [""] * len(atoms)}) + "\n")
        st["kept_" + fam] += 1
out.close()
print(dict(st))
