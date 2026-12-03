#!/usr/bin/env python3
"""Evaluate predictors on the gold set (ponder).

  eval_gold.py --gold bench/gold/gold_atoms.tsv --mpnn artefacts/models/dev0 [--hose artefacts/models/hose_dev0]
               --out artefacts/eval/gold_dev0 [--scale solvent|unified]
Writes per-atom predictions (preds.tsv) and metrics.json (overall and per source/solvent,
each predictor; paired MPNN-vs-HOSE differences).
"""
import argparse
import collections
import csv
import json
import os
import sys

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.graph import HeavyGraph  # noqa: E402
from shiftpred.metrics import paired, summary  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", required=True)
    ap.add_argument("--mpnn", action="append", default=[])
    ap.add_argument("--hose", default=None)
    ap.add_argument("--pred-file", action="append", default=[], help="NAME::JSONL with {smiles, preds:[[atom,mu,sigma]]}")
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale", default="solvent")
    ap.add_argument("--ailsa", default=None, help="lucy-ng-derep.db: today's AILSA tables, self-hits removed per compound "
                    "(INTERNAL COMPARISON ONLY: commercial predictions inside)")
    ap.add_argument("--ailsa-sources", default="ailsa", help="comma list of gold sources scored with AILSA tables")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rows = [r for r in csv.DictReader(open(a.gold), delimiter="\t") if r["shift_" + a.scale]]
    by = collections.OrderedDict()
    for r in rows:
        by.setdefault(r["gold_id"], []).append(r)
    preds = {}
    names = []
    for path in a.mpnn:
        from shiftpred.predict import Predictor

        name = "mpnn:" + "/".join(path.rstrip("/").split("/")[-2:])
        names.append(name)
        p = Predictor.load(path)
        gids = list(by)
        graphs = [HeavyGraph.from_rdkit(Chem.MolFromSmiles(by[g][0]["smiles"])) for g in gids]
        res = p.predict_many(graphs, [by[g][0]["solvent"] for g in gids])
        for g, rr in zip(gids, res):
            for r in by[g]:
                preds[(name, g, int(r["atom"]))] = rr[int(r["atom"])]["shift"]
                preds[(name + ":sigma", g, int(r["atom"]))] = rr[int(r["atom"])]["sigma"]
                preds[(name + ":support", g, int(r["atom"]))] = rr[int(r["atom"])].get("support")
        calp = os.path.join(path, "conformal.json")
        if os.path.exists(calp):
            preds[(name, "cal")] = json.load(open(calp))
    for pf in a.pred_file:
        nm, fp = pf.split("::")
        name = "file:" + nm
        names.append(name)
        got = {}
        for line in open(fp):
            d = json.loads(line)
            got[d["smiles"]] = {int(x[0]): (x[1], x[2]) for x in (d["preds"] or [])}
        for g, rr in by.items():
            pr = got.get(rr[0]["smiles"], {})
            for r in rr:
                mu, sg = pr.get(int(r["atom"]), (float("nan"), float("nan")))
                preds[(name, g, int(r["atom"]))] = mu
                preds[(name + ":sigma", g, int(r["atom"]))] = sg
    if a.hose:
        from shiftpred.baselines.hose import HoseTable

        name = "hose:" + os.path.basename(a.hose.rstrip("/"))
        names.append(name)
        t = HoseTable.load(os.path.join(a.hose, "hose_table.pkl"))
        for g, rr in by.items():
            m = Chem.MolFromSmiles(rr[0]["smiles"])
            for r in rr:
                mu, rad, cnt, sd = t.predict_atom(m, int(r["atom"]))
                preds[(name, g, int(r["atom"]))] = mu
                preds[("radius", g, int(r["atom"]))] = rad
    if a.ailsa:
        from shiftpred.baselines.ailsa_tables import AilsaTables

        name = "ailsa:tables_loo"
        names.append(name)
        t = AilsaTables(a.ailsa)
        srcs = set(a.ailsa_sources.split(","))
        for g, rr in by.items():
            m = Chem.MolFromSmiles(rr[0]["smiles"])
            use = rr[0]["source"] in srcs
            if use:
                t.set_exclusion(Chem.MolToInchiKey(m).split("-")[0])
            for r in rr:
                preds[(name, g, int(r["atom"]))] = t.predict_atom(m, int(r["atom"]))[0] if use else float("nan")
    out = open(os.path.join(a.out, "preds.tsv"), "w")
    out.write("gold_id\tsource\tsolvent\tatom\ty\t" + "\t".join(names) + "\those_radius\n")
    G, Y, S, SV, P = [], [], [], [], {n: [] for n in names}
    for g, rr in by.items():
        for r in rr:
            y = float(r["shift_" + a.scale])
            vals = [preds[(n, g, int(r["atom"]))] for n in names]
            rad = preds.get(("radius", g, int(r["atom"])), -1)
            out.write(f"{g}\t{r['source']}\t{r['solvent']}\t{r['atom']}\t{y:.3f}\t" + "\t".join(f"{v:.3f}" for v in vals) + f"\t{rad}\n")
            G.append(g); Y.append(y); S.append(r["source"]); SV.append(r["solvent"])
            for n, v in zip(names, vals):
                P[n].append(v)
    G, Y, S, SV = map(np.array, (G, Y, S, SV))
    metrics = {"scale": a.scale, "overall": {}, "by_source": {}, "by_solvent": {}, "paired": {}}
    for n in names:
        e = np.abs(np.array(P[n]) - Y)
        fin = np.isfinite(e)
        metrics["overall"][n] = summary(G[fin], e[fin])
        for key, arr in (("by_source", S), ("by_solvent", SV)):
            for v in sorted(set(arr)):
                m = (arr == v) & fin
                if m.sum() >= 20:
                    metrics[key].setdefault(v, {})[n] = summary(G[m], e[m], n_boot=500)
    from shiftpred.chem import carbon_class
    from shiftpred.uncertainty import coverage

    cls = []
    for g, rr in by.items():
        m = Chem.MolFromSmiles(rr[0]["smiles"])
        cls += [carbon_class(m.GetAtomWithIdx(int(r["atom"]))) for r in rr]
    metrics["coverage"] = {}
    from shiftpred.support import mondrian_key

    for n in names:
        cal = preds.get((n, "cal"))
        if cal:
            sig = [preds[(n + ":sigma", g, int(r["atom"]))] for g, rr in by.items() for r in rr]
            sup = [preds.get((n + ":support", g, int(r["atom"]))) for g, rr in by.items() for r in rr]
            keys = [mondrian_key(c, s) for c, s in zip(cls, sup)]
            metrics["coverage"][n] = {str(l): coverage(cal, keys, Y, P[n], sig, l) for l in (0.5, 0.8, 0.9, 0.95)}
            print(n, "coverage", {k: round(v, 3) for k, v in metrics["coverage"][n].items()})
    for i, na in enumerate(names):
        for nb in names[i + 1:]:
            ea, eb = np.abs(np.array(P[na]) - Y), np.abs(np.array(P[nb]) - Y)
            fin = np.isfinite(ea) & np.isfinite(eb)
            metrics["paired"][f"{na} - {nb}"] = paired(G[fin], ea[fin], eb[fin])
            metrics["paired"][f"{na} - {nb}"]["n_atoms"] = int(fin.sum())
    json.dump(metrics, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)
    for n in names:
        o = metrics["overall"][n]
        print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if not k.endswith("_ci")})
    for k, v in metrics["paired"].items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else vv) for kk, vv in v.items()})


if __name__ == "__main__":
    main()
