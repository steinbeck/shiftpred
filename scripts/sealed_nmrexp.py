#!/usr/bin/env python3
"""Sealed holdout, NMRexp part, in two phases (criterion 5).

Phase A (predict):  sealed_nmrexp.py predict MODEL_DIR OUT_PRED.jsonl
  Reads ONLY SMILES and solvent of the sealed rows (sealed/nmrexp_sealed_rows.txt; the list's sha256
  is checked against artefacts/metrics/sealed_commitments.json) and writes per-row environment
  predictions. The sha256 of OUT_PRED is printed; commit it before phase B.
Phase B (score):    sealed_nmrexp.py score MODEL_DIR PRED.jsonl EXPECTED_SHA256 OUT_DIR [--train-ik1 F]
  Refuses to run unless sha256(PRED) == EXPECTED_SHA256; only then reads the observed shifts and
  scores exactly like eval_nmrexp.py (assignment-free matching, MAE/P95, conformal coverage).
"""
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
from shiftpred.support import mondrian_key  # noqa: E402
from shiftpred.uncertainty import interval  # noqa: E402

P = os.path.expanduser("~/shiftprediction-private")
PARQ = f"{P}/raw/nmrexp/NMRexp_10to24_1_1004.parquet"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sealed_rows():
    path = f"{P}/sealed/nmrexp_sealed_rows.txt"
    want = json.load(open(f"{REPO}/artefacts/metrics/sealed_commitments.json"))["nmrexp_sealed_rows"]["sha256"]
    got = hashlib.sha256(open(path, "rb").read()).hexdigest()
    if got != want:
        raise SystemExit(f"sealed list changed: {got} != committed {want}")
    return [int(x) for x in open(path) if x.strip()]


def predict(mdir, out):
    from shiftpred.predict import Predictor

    rows = sealed_rows()
    t = pq.read_table(PARQ, columns=["SMILES", "NMR_solvent"])
    smiles, solv = t.column("SMILES").to_pylist(), t.column("NMR_solvent").to_pylist()
    model = Predictor.load(mdir)
    items = []
    for i in rows:
        m = Chem.MolFromSmiles(smiles[i] or "")
        if m is None or m.GetNumAtoms() > 120:
            continue
        items.append((i, m, canonical_solvent(solv[i] or "")))
    with open(out, "w") as fh:
        for s in range(0, len(items), 256):
            ch = items[s:s + 256]
            res = model.predict_many([HeavyGraph.from_rdkit(it[1]) for it in ch], [it[2] for it in ch])
            for (i, m, sv), pr in zip(ch, res):
                ranks = list(Chem.CanonicalRankAtoms(m, breakTies=False))
                agg = collections.defaultdict(list)
                for at in m.GetAtoms():
                    if at.GetSymbol() == "C":
                        r = pr[at.GetIdx()]
                        agg[ranks[at.GetIdx()]].append((r["shift"], r["sigma"],
                                                        mondrian_key(carbon_class(at), r.get("support"))))
                env = [[round(float(np.mean([x[0] for x in v])), 4), round(float(np.mean([x[1] for x in v])), 4), v[0][2]]
                       for k, v in sorted(agg.items())]
                fh.write(json.dumps({"row": i, "ik1": Chem.MolToInchiKey(m).split("-")[0], "env": env}) + "\n")
    print("predictions", len(items), "sha256", hashlib.sha256(open(out, "rb").read()).hexdigest())


def score(mdir, pred, expected, outdir, train_ik1=None):
    got = hashlib.sha256(open(pred, "rb").read()).hexdigest()
    if got != expected:
        raise SystemExit(f"prediction file hash {got} != committed {expected}")
    os.makedirs(outdir, exist_ok=True)
    cal = json.load(open(os.path.join(mdir, "conformal.json")))
    train = {l.strip() for l in open(train_ik1)} if train_ik1 else set()
    proc = pq.read_table(PARQ, columns=["NMR_processed"]).column("NMR_processed").to_pylist()
    G, E, NOV, COV = [], [], [], {l: [] for l in ("0.5", "0.8", "0.9", "0.95")}
    stats = collections.Counter()
    for line in open(pred):
        d = json.loads(line)
        stats["predicted"] += 1
        try:
            obs = sorted({round(float(x[0]), 2) for x in ast.literal_eval(proc[d["row"]]) if x and x[0] is not None})
        except Exception:  # noqa: BLE001
            continue
        env = d["env"]
        if not env or not (0.7 * len(env) <= len(obs) <= 1.1 * len(env)):
            continue
        stats["scored"] += 1
        cost = np.abs(np.array(obs)[:, None] - np.array([e[0] for e in env])[None, :])
        r, c = linear_sum_assignment(cost)
        nov = d["ik1"] not in train
        for oi, ej in zip(r, c):
            y, (mu, sg, key) = obs[oi], env[ej]
            G.append(d["row"])
            E.append(abs(y - mu))
            NOV.append(nov)
            for l in COV:
                lo, hi = interval(cal, key, mu, sg, float(l))
                COV[l].append((lo <= y <= hi, nov))
    G, E, NOV = np.array(G), np.array(E), np.array(NOV)
    out = {"stats": dict(stats), "prediction_sha256": got, "all": summary(G, E, n_boot=500),
           "novel": summary(G[NOV], E[NOV], n_boot=500) if NOV.any() else None,
           "coverage_all": {l: float(np.mean([x[0] for x in v])) for l, v in COV.items()},
           "coverage_novel": {l: float(np.mean([x[0] for x in v if x[1]])) for l, v in COV.items()},
           "interval_scale": cal.get("scale", 1.0)}
    json.dump(out, open(os.path.join(outdir, "metrics.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k not in ("all", "novel")}, indent=1))
    print("all", {k: round(v, 3) for k, v in out["all"].items() if isinstance(v, float)})


if __name__ == "__main__":
    if sys.argv[1] == "predict":
        predict(sys.argv[2], sys.argv[3])
    else:
        tr = sys.argv[sys.argv.index("--train-ik1") + 1] if "--train-ik1" in sys.argv else None
        score(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], tr)
