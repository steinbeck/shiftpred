#!/usr/bin/env python3
"""Assignment-free gold evaluation (Jena, Sheldon): optimal matching within multiplicity classes.

Each predictor's carbon predictions are averaged over symmetry-equivalent atoms (the raw peak
list has one line per environment), mapped to multiplicity classes C / CH2 / CH-or-CH3 and
matched to the raw peaks (sorted within classes when the class counts agree, otherwise a
minimum-cost matching with class mismatches penalised). The resulting MAE is optimistic in the
same way for every predictor; it is reported as its own stratum, never mixed with atom-level gold.

  eval_gold_b.py --gold data/jena/gold_b.jsonl --mpnn MODEL_DIR [--hose HOSE_DIR] --out OUT_DIR
Writes per-compound errors keyed by gold_id (numbers only) and metrics.json.
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.graph import HeavyGraph  # noqa: E402
from shiftpred.metrics import paired, summary  # noqa: E402
from shiftpred.scoring import assign  # noqa: E402

CLS = {"C": 0, "CH2": 2, "CH/CH3": 13}


def env_preds(mol, per_atom, per_sigma=None, per_support=None):
    """Per-environment (mu, sigma, class key, carbon class) from per-atom predictions."""
    from shiftpred.chem import carbon_class

    ranks = Chem.CanonicalRankAtoms(mol, breakTies=False)
    d = collections.defaultdict(list)
    nh, cl = {}, {}
    for a in mol.GetAtoms():
        if a.GetSymbol() == "C" and a.GetIdx() in per_atom:
            sg = per_sigma[a.GetIdx()] if per_sigma else 1.0
            d[ranks[a.GetIdx()]].append((per_atom[a.GetIdx()], sg))
            h = a.GetTotalNumHs()
            nh[ranks[a.GetIdx()]] = 13 if h in (1, 3) else h
            from shiftpred.support import mondrian_key

            cl[ranks[a.GetIdx()]] = mondrian_key(carbon_class(a), per_support.get(a.GetIdx()) if per_support else None)
    return [(float(np.mean([x[0] for x in v])), float(np.mean([x[1] for x in v])), nh[k], cl[k]) for k, v in d.items()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--mpnn", action="append", default=[])
    ap.add_argument("--hose", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", default="solvent_scale")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    recs = [json.loads(l) for l in open(a.gold)]
    recs = [r for r in recs if sum(1 for p in r["peaks"] if p[a.scale] is not None) >= 5]
    mols = [Chem.MolFromSmiles(r["smiles"]) for r in recs]
    preds, sig, cals, sup = {}, {}, {}, {}
    for path in a.mpnn:
        from shiftpred.predict import Predictor

        name = "mpnn:" + os.path.basename(path.rstrip("/"))
        p = Predictor.load(path)
        res = p.predict_many([HeavyGraph.from_rdkit(m) for m in mols], [r["solvent"] for r in recs])
        preds[name] = [{k: v["shift"] for k, v in rr.items()} for rr in res]
        sig[name] = [{k: v["sigma"] for k, v in rr.items()} for rr in res]
        sup[name] = [{k: v.get("support") for k, v in rr.items()} for rr in res]
        calp = os.path.join(path, "conformal.json")
        if os.path.exists(calp):
            cals[name] = json.load(open(calp))
    if a.hose:
        from shiftpred.baselines.hose import HoseTable

        t = HoseTable.load(os.path.join(a.hose, "hose_table.pkl"))
        preds["hose"] = [{at.GetIdx(): t.predict_atom(m, at.GetIdx())[0] for at in m.GetAtoms() if at.GetSymbol() == "C"}
                         for m in mols]
    G, E = [], collections.defaultdict(list)
    from shiftpred.uncertainty import interval

    COV = collections.defaultdict(lambda: collections.defaultdict(list))
    for i, (r, m) in enumerate(zip(recs, mols)):
        exp = [(p[a.scale], CLS.get(p["mult"]) if p["mult"] else None) for p in r["peaks"] if p[a.scale] is not None]
        if any(h is None for _, h in exp):
            exp = [(x, None) for x, _ in exp]
        n = None
        for name, pr in preds.items():
            envs = env_preds(m, pr[i], sig[name][i] if name in sig else None, sup[name][i] if name in sup else None)
            pairs = assign(exp, envs)
            errs = [abs(x - mu) for x, mu, _, _ in pairs]
            if name in cals:
                for x, mu, sg, cl in pairs:
                    for lev in ("0.5", "0.8", "0.9", "0.95"):
                        lo, hi = interval(cals[name], cl, mu, sg, float(lev))
                        COV[name][lev].append(lo <= x <= hi)
            E[name].append(errs)
            n = len(errs)
        G += [r["gold_id"]] * n
    metrics = {"n_compounds": len(recs), "overall": {}, "paired": {}}
    names = list(preds)
    flat = {k: np.concatenate([np.array(v) for v in E[k]]) for k in names}
    G = np.array(G)
    for k in names:
        metrics["overall"][k] = summary(G, flat[k])
    for i, x in enumerate(names):
        for y in names[i + 1:]:
            metrics["paired"][f"{x} - {y}"] = paired(G, flat[x], flat[y])
    metrics["coverage"] = {k: {lev: float(np.mean(v)) for lev, v in d.items()} for k, d in COV.items()}
    json.dump(metrics, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    print("coverage", metrics["coverage"])
    for k in names:
        print(k, {kk: round(v, 3) if isinstance(v, float) else v for kk, v in metrics["overall"][k].items() if not kk.endswith("ci")})


if __name__ == "__main__":
    main()
