#!/usr/bin/env python3
"""Jonas-style split for literature comparison only: random 80/20 by molecule (salted hash of the
canonical SMILES; all spectra of a molecule on one side), elements {H,C,O,N,P,S,F,Cl}, <= 64 atoms
including H, as in Jonas & Kuhn 2019. NOT the identical split file; reported as 'Jonas-style'.
Exclusion lists are applied as everywhere else. Output: rec_id ik1 key split (train/valid/test,
valid = 10 % of the 80 % training part)."""
import glob, gzip, hashlib, json, os, sys
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
P = os.path.expanduser("~/shiftprediction-private")
excl = set()
for f in glob.glob(f"{P}/bench/exclusions/*.ik1"):
    excl |= {l.strip() for l in open(f) if l.strip()}
sealed = set()
for f in glob.glob(f"{P}/sealed/*.recids"):
    sealed |= {l.strip() for l in open(f) if l.strip()}
ok = set("HCONPSF") | {"Cl"}
n = {"train": 0, "valid": 0, "test": 0, "filtered": 0}
with gzip.open(sys.argv[1], "rt") as fh, open(sys.argv[2], "w") as out:
    out.write("rec_id\tik1\tscaffold_key\tsplit\n")
    for line in fh:
        r = json.loads(line)
        if r["ik1"] in excl or r["rec_id"] in sealed:
            continue
        m = Chem.MolFromSmiles(r["smiles"])
        if m is None or any(a.GetSymbol() not in ok for a in m.GetAtoms()) or Chem.AddHs(m).GetNumAtoms() > 64:
            n["filtered"] += 1
            continue
        u = int(hashlib.sha256(("jonas" + r["smiles"]).encode()).hexdigest()[:12], 16) / 16 ** 12
        sp = "test" if u < 0.2 else ("valid" if u < 0.28 else "train")
        n[sp] += 1
        out.write(f"{r['rec_id']}\t{r['ik1']}\t{hashlib.sha256(r['smiles'].encode()).hexdigest()[:12]}\t{sp}\n")
print(json.dumps(n))
