#!/usr/bin/env python3
"""Training-data extraction: nmrshiftdb2 measured 13C spectra -> per-spectrum records.

Input: nmrshiftdb2withsignals.sd (dump of 2026-03-15) and, for provenance, nmrshiftdb2.nmredata.sd
(AUTHOR_LITERATURE per molecule) and the MariaDB import of the (2022-06) SQL dump for deposition dates.
Calculated spectra (Program / NMRProgram present) are dropped. No exclusion list is applied here
(that happens on ponder, D-002).

Per record we keep: source, licence, record id, molecule id, spectrum index, canonical isomeric
SMILES with shifts re-indexed to canonical atom order, InChIKey, solvent (raw + canonical),
temperature, field, assignment method, literature text/year, deposition date (where known),
per-atom shift + reported multiplicity + flags:
  mult_mismatch   reported multiplicity (Q/T/D/S) disagrees with the structure's H count
  non_carbon      assigned atom is not a carbon (record kept, atom dropped)
  dup_atom        several signals on one atom with different values (mean kept, flagged)
Output: data/nsdb_records.jsonl.gz (one JSON object per spectrum) + summary JSON on stdout.
"""
import collections
import gzip
import json
import os
import re
import subprocess
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.chem import canonical_order, ik1  # noqa: E402
from shiftpred.data.nmrshiftdb2_sd import MULT_H, is_calculated, iter_records  # noqa: E402
from shiftpred.gold.process import canonical_solvent  # noqa: E402

LICENCE = "nmrshiftdb2 open content licence (ODbL-style; derived software must be open source)"


def nmrshiftdb_solvent(raw: str):
    if not raw:
        return None
    m = re.search(r"\(([^)]+)\)", raw)
    cand = [raw]
    if m:
        cand.insert(0, m.group(1))
    for c in cand:
        s = canonical_solvent(c.replace("-D6", "").replace("D6", "").strip())
        if s:
            return s
    low = raw.lower()
    for key, s in (("chloroform", "CDCl3"), ("methanol", "CD3OD"), ("dimethylsulphoxide", "DMSO"),
                   ("dmso", "DMSO"), ("benzene", "C6D6"), ("acetone", "Acetone"), ("pyridin", "Pyr"),
                   ("deuteriumoxide", "D2O"), ("d2o", "D2O"), ("acetonitril", "CD3CN"),
                   ("dichloromethane", "CD2Cl2"), ("methylenechloride", "CD2Cl2"),
                   ("tetrahydrofuran", "THF"), ("toluene", "Tol"), ("dimethylformamide", "DMF")):
        if key in low.replace(" ", ""):
            return s
    return None


def literature_by_mol(nmredata_path):
    lit = {}
    cur_id, cur_lit = None, None
    key = None
    with open(nmredata_path, errors="replace") as fh:
        for line in fh:
            if line.startswith("$$$$"):
                if cur_id is not None and cur_lit:
                    lit[cur_id] = cur_lit
                cur_id, cur_lit, key = None, None, None
                continue
            m = re.match(r"^>\s*<(.+?)>", line)
            if m:
                key = m.group(1)
                continue
            if key == "NMREDATA_ID":
                m2 = re.search(r"DB_ID=(\d+)", line)
                if m2:
                    cur_id = int(m2.group(1))
            elif key == "AUTHOR_LITERATURE" and line.strip():
                cur_lit = (cur_lit + " " if cur_lit else "") + line.strip()
    return lit


def sql_dates(priv):
    pw = open(f"{priv}/db/rootpw").read().strip()
    q = ("select s.MOLECULE_ID, min(s.DATE) from SPECTRUM s where s.SPECTRUM_TYPE_ID=1 "
         "group by s.MOLECULE_ID")
    out = subprocess.run(["docker", "exec", "nsdb-maria", "mariadb", "-uroot", f"-p{pw}", "nmrshiftdb",
                          "-N", "-e", q], capture_output=True, text=True).stdout
    d = {}
    for line in out.splitlines():
        a, b = line.split("\t")
        d[int(a)] = b
    return d


def main(priv, out_path):
    raw = f"{priv}/raw/nmrshiftdb2"
    lit = literature_by_mol(f"{raw}/nmrshiftdb2.nmredata.sd")
    dates = sql_dates(priv)
    stats = collections.Counter()
    with gzip.open(out_path, "wt") as out:
        for rec in iter_records(f"{raw}/nmrshiftdb2withsignals.sd"):
            specs = [s for s in rec.spectra if s.nucleus == "13C"]
            if not specs:
                continue
            meas = [s for s in specs if not is_calculated(s)]
            stats["calculated_spectra_dropped"] += len(specs) - len(meas)
            if not meas:
                continue
            mol = Chem.MolFromMolBlock(rec.molblock)
            if mol is None:
                stats["unparseable_molecule"] += 1
                continue
            try:
                smi, order = canonical_order(mol)
            except Exception:  # noqa: BLE001
                stats["canonicalisation_failed"] += 1
                continue
            new_of = {old: k for k, old in enumerate(order)}
            ikey = Chem.MolToInchiKey(mol) or rec.inchikey
            ltxt = lit.get(rec.nmrshiftdb_id)
            ly = None
            if ltxt:
                m = re.search(r"vol\.\s*\d+/(\d{4})", ltxt) or re.search(r"\b(19\d\d|20\d\d)\b", ltxt)
                ly = int(m.group(1)) if m else None
            for s in meas:
                per_atom = collections.defaultdict(list)
                flags = collections.Counter()
                for shift, mult, a in s.signals:
                    if a < 0 or a >= mol.GetNumAtoms():
                        flags["bad_index"] += 1
                        continue
                    at = mol.GetAtomWithIdx(a)
                    if at.GetSymbol() != "C":
                        flags["non_carbon"] += 1
                        continue
                    per_atom[a].append((shift, mult))
                atoms, shifts, mults, aflags = [], [], [], []
                for a, vals in sorted(per_atom.items()):
                    sh = [v for v, _ in vals]
                    f = []
                    if max(sh) - min(sh) > 0.05:
                        f.append("dup_atom")
                    mult = next((m for _, m in vals if m), None)
                    nh = mol.GetAtomWithIdx(a).GetTotalNumHs()
                    if mult is not None and MULT_H[mult] != nh:
                        f.append("mult_mismatch")
                    atoms.append(new_of[a])
                    shifts.append(round(sum(sh) / len(sh), 3))
                    mults.append(mult)
                    aflags.append(",".join(f))
                if not atoms:
                    stats["no_carbon_signals"] += 1
                    continue
                ncarb = sum(1 for at in mol.GetAtoms() if at.GetSymbol() == "C")
                obj = {
                    "rec_id": f"nsdb:{rec.nmrshiftdb_id}:{s.index}", "source": "nmrshiftdb2", "licence": LICENCE,
                    "doi": f"10.18716/nmrshiftdb2/{rec.nmrshiftdb_id}", "mol_id": rec.nmrshiftdb_id,
                    "spec_index": s.index, "smiles": smi, "inchikey": ikey, "ik1": ik1(ikey),
                    "n_heavy": mol.GetNumAtoms(), "n_carbon": ncarb,
                    "solvent_raw": s.meta.get("solvent"), "solvent": nmrshiftdb_solvent(s.meta.get("solvent") or ""),
                    "temperature": s.meta.get("temperature"), "field": s.meta.get("field"),
                    "assignment_method": s.meta.get("assignment_method"),
                    "literature": ltxt, "literature_year": ly,
                    "deposited": dates.get(rec.nmrshiftdb_id),
                    "atoms": atoms, "shifts": shifts, "mults": mults, "flags": aflags,
                    "record_flags": dict(flags),
                }
                out.write(json.dumps(obj) + "\n")
                stats["records"] += 1
                stats["atoms"] += len(atoms)
                stats["atoms_mult_mismatch"] += sum("mult_mismatch" in f for f in aflags)
                stats["records_with_literature"] += bool(ltxt)
                stats["records_with_date"] += rec.nmrshiftdb_id in dates
                stats["records_complete"] += len(atoms) == ncarb
    print(json.dumps(dict(stats), indent=1))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
