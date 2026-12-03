#!/usr/bin/env python3
"""Unassigned NMRexp 13C peak lists as auxiliary training data (experiment E-009; ponder).

Rows used: source DOI year <= YMAX (default 2022; 2023 is kept unseen as the retrospective proxy of
the sealed set, 2024+ is sealed, undated rows are excluded), constitution not in any exclusion list
(bench/exclusions/*.ik1). Each spectrum: unique observed values (2 decimals); carbons grouped into
symmetry environments (canonical ranks, no tie breaking); kept only when the number of unique
signals equals the number of environments (then sorted matching is well posed). One spectrum per
(constitution, solvent). Deterministic sample of at most --max spectra.
Output JSONL.gz: {"rec_id": "nmrexp:<row>", "smiles", "solvent", "env": [env id per carbon atom index
or -1], "obs": sorted unique shifts, "n_env"} — atom indices refer to RDKit's parse of `smiles`.
"""
import argparse
import ast
import glob
import gzip
import hashlib
import json
import os
import sys

import pyarrow.parquet as pq
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.gold.process import canonical_solvent  # noqa: E402

P = os.path.expanduser("~/shiftprediction-private")
PARQ = f"{P}/raw/nmrexp/NMRexp_10to24_1_1004.parquet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ymax", type=int, default=2022)
    ap.add_argument("--max", type=int, default=250000)
    a = ap.parse_args()
    sealed = {int(x) for x in open(f"{P}/sealed/nmrexp_sealed_rows.txt") if x.strip()}
    undated = {int(x) for x in open(f"{P}/sealed/nmrexp_undated_rows.txt") if x.strip()}
    yr = {}
    for line in open(f"{P}/sealed/nmrexp_doi_years.tsv"):
        d, y, _ = line.rstrip("\n").split("\t")
        yr[d] = int(y) if y else None
    excl = set()
    for f in glob.glob(f"{P}/bench/exclusions/*.ik1"):
        excl |= {l.strip() for l in open(f) if l.strip()}
    t = pq.read_table(PARQ, columns=["Filename", "NMR_type"])
    fn, ty = t.column("Filename").to_pylist(), t.column("NMR_type").to_pylist()
    rows = [i for i, x in enumerate(ty) if x and "13C" in x and i not in sealed and i not in undated
            and yr.get(fn[i]) is not None and yr[fn[i]] <= a.ymax]
    rows.sort(key=lambda i: hashlib.sha256(f"e009{i}".encode()).hexdigest())
    full = pq.read_table(PARQ, columns=["SMILES", "NMR_solvent", "NMR_processed"])
    smiles, solv, proc = (full.column(c).to_pylist() for c in ("SMILES", "NMR_solvent", "NMR_processed"))
    seen, n, st = set(), 0, {"candidates": len(rows), "excluded_ik1": 0, "count_mismatch": 0, "dup": 0, "bad": 0}
    with gzip.open(a.out, "wt") as out:
        for i in rows:
            if n >= a.max:
                break
            m = Chem.MolFromSmiles(smiles[i] or "")
            if m is None or m.GetNumAtoms() > 100:
                st["bad"] += 1
                continue
            ik = Chem.MolToInchiKey(m).split("-")[0]
            if ik in excl:
                st["excluded_ik1"] += 1
                continue
            sv = canonical_solvent(solv[i] or "")
            if (ik, sv) in seen:
                st["dup"] += 1
                continue
            try:
                obs = sorted({round(float(x[0]), 2) for x in ast.literal_eval(proc[i]) if x and x[0] is not None})
            except Exception:  # noqa: BLE001
                st["bad"] += 1
                continue
            smi = Chem.MolToSmiles(m)
            m2 = Chem.MolFromSmiles(smi)
            ranks = list(Chem.CanonicalRankAtoms(m2, breakTies=False))
            cr = sorted({ranks[at.GetIdx()] for at in m2.GetAtoms() if at.GetSymbol() == "C"})
            if len(obs) != len(cr) or len(cr) < 3:
                st["count_mismatch"] += 1
                continue
            env_id = {r: k for k, r in enumerate(cr)}
            env = [env_id[ranks[at.GetIdx()]] if at.GetSymbol() == "C" else -1 for at in m2.GetAtoms()]
            seen.add((ik, sv))
            out.write(json.dumps({"rec_id": f"nmrexp:{i}", "smiles": smi, "solvent": sv, "env": env, "obs": obs,
                                  "n_env": len(cr)}) + "\n")
            n += 1
    st["written"] = n
    print(json.dumps(st))


if __name__ == "__main__":
    main()
