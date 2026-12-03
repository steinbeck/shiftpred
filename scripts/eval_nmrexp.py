#!/usr/bin/env python3
"""Assignment-free evaluation on NMRexp literature peak lists (ponder).

Selection: --rows FILE (row indices, e.g. the sealed list; FINAL RUN ONLY for sealed rows) or
--years Y1-Y2 (rows whose source DOI year, from sealed/nmrexp_doi_years.tsv, lies in the range;
sealed and undated rows are always refused in this mode). Optional --sample N (deterministic).
Per spectrum: the model's carbon predictions are averaged over symmetry-equivalent atoms; observed
signals (unique values) are matched to environments by minimum-cost bipartite matching. Spectra
whose signal count is outside [0.7, 1.1] x environments are skipped (missing/extra lines).
Reports MAE / P95 (assignment-free, optimistic in the same way for every model), conformal coverage
at 0.5/0.8/0.9/0.95 for the matched pairs, overall and for constitutions absent from training
(--train-ik1 FILE). Per-spectrum numbers go to OUT/per_spectrum.tsv for bootstrap CIs.
"""
import argparse
import ast
import collections
import hashlib
import json
import os
import sys

import numpy as np
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from scipy.optimize import linear_sum_assignment

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.chem import carbon_class  # noqa: E402
from shiftpred.gold.process import canonical_solvent  # noqa: E402
from shiftpred.graph import HeavyGraph  # noqa: E402
from shiftpred.metrics import summary  # noqa: E402
from shiftpred.predict import Predictor  # noqa: E402
from shiftpred.uncertainty import interval  # noqa: E402
from shiftpred.support import mondrian_key  # noqa: E402

P = os.path.expanduser("~/shiftprediction-private")
PARQ = f"{P}/raw/nmrexp/NMRexp_10to24_1_1004.parquet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows", default=None)
    ap.add_argument("--years", default=None)
    ap.add_argument("--sample", type=int, default=0)
    ap.add_argument("--train-ik1", default=None)
    ap.add_argument("--scales", default="1.0", help="comma list of interval scale factors to report")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    sealed = {int(x) for x in open(f"{P}/sealed/nmrexp_sealed_rows.txt") if x.strip()}
    undated = {int(x) for x in open(f"{P}/sealed/nmrexp_undated_rows.txt") if x.strip()}
    t = pq.read_table(PARQ, columns=["Filename", "NMR_type"])
    fn, ty = t.column("Filename").to_pylist(), t.column("NMR_type").to_pylist()
    if a.rows:
        rows = sorted(int(x) for x in open(a.rows) if x.strip())
    else:
        y1, y2 = map(int, a.years.split("-"))
        yr = {}
        for line in open(f"{P}/sealed/nmrexp_doi_years.tsv"):
            d, y, _ = line.rstrip("\n").split("\t")
            yr[d] = int(y) if y else None
        rows = [i for i, x in enumerate(ty) if x and "13C" in x and i not in sealed and i not in undated
                and yr.get(fn[i]) is not None and y1 <= yr[fn[i]] <= y2]
    if a.sample and len(rows) > a.sample:
        rows = sorted(rows, key=lambda i: hashlib.sha256(str(i).encode()).hexdigest())[: a.sample]
    rows_set = set(rows)
    full = pq.read_table(PARQ, columns=["SMILES", "NMR_solvent", "NMR_processed"])
    smiles = full.column("SMILES").to_pylist()
    solv = full.column("NMR_solvent").to_pylist()
    proc = full.column("NMR_processed").to_pylist()
    train = set(l.strip() for l in open(a.train_ik1)) if a.train_ik1 else set()
    model = Predictor.load(a.model)
    cal = json.load(open(os.path.join(a.model, "conformal.json")))
    scales = [float(x) for x in a.scales.split(",")]
    items = []
    for i in rows:
        m = Chem.MolFromSmiles(smiles[i] or "")
        if m is None or m.GetNumAtoms() > 120:
            continue
        try:
            obs = sorted({round(float(x[0]), 2) for x in ast.literal_eval(proc[i]) if x and x[0] is not None})
        except Exception:  # noqa: BLE001
            continue
        ranks = list(Chem.CanonicalRankAtoms(m, breakTies=False))
        envs = sorted({ranks[at.GetIdx()] for at in m.GetAtoms() if at.GetSymbol() == "C"})
        if not envs or not (0.7 * len(envs) <= len(obs) <= 1.1 * len(envs)):
            continue
        items.append((i, m, ranks, envs, obs, canonical_solvent(solv[i] or "")))
    stats = collections.Counter(selected=len(rows), usable=len(items))
    G, E, NOVEL, COV = [], [], [], {l: [] for l in ("0.5", "0.8", "0.9", "0.95")}
    SC = {sc: [] for sc in scales}
    per = open(os.path.join(a.out, "per_spectrum.tsv"), "w")
    per.write("row\tnovel\tn\tmae\n")
    for s in range(0, len(items), 256):
        ch = items[s:s + 256]
        res = model.predict_many([HeavyGraph.from_rdkit(it[1]) for it in ch], [it[5] for it in ch])
        for (i, m, ranks, envs, obs, sv), pr in zip(ch, res):
            agg = collections.defaultdict(list)
            for at in m.GetAtoms():
                if at.GetSymbol() == "C":
                    agg[ranks[at.GetIdx()]].append((pr[at.GetIdx()]["shift"], pr[at.GetIdx()]["sigma"],
                                                    mondrian_key(carbon_class(at), pr[at.GetIdx()].get("support"))))
            env = [(np.mean([x[0] for x in agg[k]]), np.mean([x[1] for x in agg[k]]), agg[k][0][2]) for k in envs]
            cost = np.abs(np.array(obs)[:, None] - np.array([e[0] for e in env])[None, :])
            r, c = linear_sum_assignment(cost)
            novel = Chem.MolToInchiKey(m).split("-")[0] not in train
            errs = []
            for oi, ej in zip(r, c):
                y, (mu, sg, cl) = obs[oi], env[ej]
                errs.append(abs(y - mu))
                for l in COV:
                    lo, hi = interval(cal, cl, mu, sg, float(l))
                    COV[l].append((lo <= y <= hi, novel))
                if l == "0.95":
                    for sc in scales:
                        c2 = dict(cal)
                        c2["scale"] = sc
                        lo, hi = interval(c2, cl, mu, sg, 0.9)
                        SC[sc].append(lo <= y <= hi)
            G += [i] * len(errs)
            E += errs
            NOVEL += [novel] * len(errs)
            per.write(f"{i}\t{int(novel)}\t{len(errs)}\t{np.mean(errs):.4f}\n")
    G, E, NOVEL = np.array(G), np.array(E), np.array(NOVEL)
    out = {"stats": dict(stats), "all": summary(G, E, n_boot=500),
           "novel": summary(G[NOVEL], E[NOVEL], n_boot=500) if NOVEL.any() else None,
           "coverage_all": {l: float(np.mean([x[0] for x in v])) for l, v in COV.items()},
           "coverage_novel": {l: float(np.mean([x[0] for x in v if x[1]])) for l, v in COV.items()},
           "coverage90_by_scale": {str(sc): float(np.mean(v)) for sc, v in SC.items()}}
    json.dump(out, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "all" and k != "novel"}, indent=1))
    print("all", {k: round(v, 3) for k, v in out["all"].items() if isinstance(v, float)})
    if out["novel"]:
        print("novel", {k: round(v, 3) for k, v in out["novel"].items() if isinstance(v, float)})


if __name__ == "__main__":
    main()
