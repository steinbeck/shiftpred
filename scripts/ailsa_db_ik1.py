#!/usr/bin/env python3
"""Index AILSA's lucy-ng-derep.db by InChIKey first block (COCONUT rows have SMILES but no key,
nmrshiftdb rows have InChI/key but no SMILES). Writes raw/ailsa_db/ik1_index.sqlite:
table idx(compound_id INTEGER PRIMARY KEY, ik1 TEXT, smiles TEXT) with an index on ik1."""
import os, sqlite3, sys
from multiprocessing import Pool
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
P = os.path.expanduser("~/shiftprediction-private/raw/ailsa_db")

def work(row):
    cid, smi, inchi, key = row
    m = None
    if smi:
        m = Chem.MolFromSmiles(smi)
    elif inchi:
        m = Chem.MolFromInchi(inchi)
    if m is None:
        return cid, (key or "").split("-")[0], smi or ""
    k = Chem.MolToInchiKey(m) or key or ""
    return cid, k.split("-")[0], smi or Chem.MolToSmiles(m)

src = sqlite3.connect(f"file:{P}/lucy-ng-derep.db?mode=ro", uri=True)
rows = src.execute("select id, smiles, inchi, inchi_key from compounds").fetchall()
out = sqlite3.connect(f"{P}/ik1_index.sqlite")
out.execute("drop table if exists idx")
out.execute("create table idx(compound_id INTEGER PRIMARY KEY, ik1 TEXT, smiles TEXT)")
with Pool(32) as pool:
    out.executemany("insert into idx values (?,?,?)", pool.imap_unordered(work, rows, chunksize=2000))
out.execute("create index i_ik1 on idx(ik1)")
out.commit()
print("indexed", out.execute("select count(*), count(distinct ik1) from idx").fetchone())
