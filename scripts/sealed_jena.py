#!/usr/bin/env python3
"""Sealed holdout, Jena part (Sheldon only), in two phases (criterion 5).

Phase A: sealed_jena.py predict MODEL_DIR OUT_PRED.jsonl
  Structures of the sealed compounds (papers from 2024; ids in data/jena/sealed_ids.txt, sha256 checked
  against the committed value) -> per-environment predictions; no spectrum is read. Prints the sha256.
Phase B: sealed_jena.py score MODEL_DIR PRED.jsonl EXPECTED_SHA256 OUT_DIR
  Refuses unless the prediction hash matches; then runs the frozen raw-data builder
  (gold_jena.py --include-sealed -> data/jena/sealed_gold.jsonl) and scores assignment-free
  (multiplicity-class matching, as eval_gold_b.py), reporting MAE and conformal coverage.
"""
import collections
import csv
import glob
import hashlib
import json
import os
import subprocess
import sys

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.chem import carbon_class  # noqa: E402
from shiftpred.graph import HeavyGraph  # noqa: E402
from shiftpred.metrics import summary  # noqa: E402
from shiftpred.scoring import assign  # noqa: E402
from shiftpred.support import mondrian_key  # noqa: E402
from shiftpred.uncertainty import interval  # noqa: E402

IDX = "/mnt/raid_drive/chris/jena-nmr-arndt-index"
OUT = "/mnt/raid_drive/chris/shiftprediction-private/data/jena"
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLS = {"C": 0, "CH2": 2, "CH/CH3": 13}


def sealed_structures():
    want = json.load(open(f"{REPO}/artefacts/metrics/sealed_commitments.json"))["jena_sealed_ids"]["sha256"]
    got = hashlib.sha256(open(f"{OUT}/sealed_ids.txt", "rb").read()).hexdigest()
    if got != want:
        raise SystemExit(f"sealed id list changed: {got} != {want}")
    ids = {l.strip() for l in open(f"{OUT}/sealed_ids.txt") if l.strip()}
    years = {}
    for f in glob.glob(f"{IDX}/si-extraktion/*.json"):
        d = json.load(open(f))
        if isinstance(d, dict) and "short" in d:
            years[d["short"]] = d.get("year")
    out = {}
    for r in csv.DictReader(open(f"{IDX}/abgleich/zuordnung.csv")):
        gid = "jena:" + hashlib.sha256(f"{r['paper']}|{r['compound']}".encode()).hexdigest()[:12]
        if gid in ids and r["smiles"] and gid not in out:
            out[gid] = (r["smiles"], r["exp_solvent"])
    return out


def predict(mdir, outp):
    from shiftpred.gold.process import canonical_solvent
    from shiftpred.predict import Predictor

    st = sealed_structures()
    p = Predictor.load(mdir)
    gids = sorted(st)
    mols = [Chem.MolFromSmiles(st[g][0]) for g in gids]
    res = p.predict_many([HeavyGraph.from_rdkit(m) for m in mols], [canonical_solvent(st[g][1] or "") for g in gids])
    with open(outp, "w") as fh:
        for g, m, pr in zip(gids, mols, res):
            ranks = list(Chem.CanonicalRankAtoms(m, breakTies=False))
            agg = collections.defaultdict(list)
            for a in m.GetAtoms():
                if a.GetSymbol() == "C":
                    r = pr[a.GetIdx()]
                    h = a.GetTotalNumHs()
                    agg[ranks[a.GetIdx()]].append((r["shift"], r["sigma"], 13 if h in (1, 3) else h,
                                                   mondrian_key(carbon_class(a), r.get("support"))))
            env = [[round(float(np.mean([x[0] for x in v])), 4), round(float(np.mean([x[1] for x in v])), 4), v[0][2], v[0][3]]
                   for k, v in sorted(agg.items())]
            fh.write(json.dumps({"gold_id": g, "env": env}) + "\n")
    print("compounds", len(gids), "sha256", hashlib.sha256(open(outp, "rb").read()).hexdigest())


def score(mdir, pred, expected, outdir):
    got = hashlib.sha256(open(pred, "rb").read()).hexdigest()
    if got != expected:
        raise SystemExit(f"prediction hash {got} != committed {expected}")
    os.makedirs(outdir, exist_ok=True)
    subprocess.run([sys.executable, "-I", os.path.join(REPO, "scripts", "gold_jena.py"), "--include-sealed"], check=True)
    cal = json.load(open(os.path.join(mdir, "conformal.json")))
    preds = {json.loads(l)["gold_id"]: json.loads(l)["env"] for l in open(pred)}
    G, E, COV = [], [], {l: [] for l in ("0.5", "0.8", "0.9", "0.95")}
    n = 0
    for line in open(f"{OUT}/sealed_gold.jsonl"):
        r = json.loads(line)
        env = preds.get(r["gold_id"])
        exp = [(p["solvent_scale"], CLS.get(p["mult"]) if p["mult"] else None) for p in r["peaks"] if p["solvent_scale"] is not None]
        if not env or len(exp) < 5:
            continue
        if any(h is None for _, h in exp):
            exp = [(x, None) for x, _ in exp]
        pairs = assign(exp, [(e[0], e[1], e[2], e[3]) for e in env])
        n += 1
        for x, mu, sg, key in pairs:
            G.append(r["gold_id"])
            E.append(abs(x - mu))
            for l in COV:
                lo, hi = interval(cal, key, mu, sg, float(l))
                COV[l].append(lo <= x <= hi)
    out = {"n_compounds": n, "prediction_sha256": got, "all": summary(np.array(G), np.array(E), n_boot=500),
           "coverage": {l: float(np.mean(v)) for l, v in COV.items()}, "interval_scale": cal.get("scale", 1.0)}
    json.dump(out, open(os.path.join(outdir, "metrics.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "predict":
        predict(sys.argv[2], sys.argv[3])
    else:
        score(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5])
