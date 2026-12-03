#!/usr/bin/env python3
"""Discrimination referees: score candidate sets with a calibrated DP4-style posterior (ponder).

  eval_discrimination.py --cases bench/4b/ailsa_cases.jsonl [--cases ...] --mpnn MODEL_DIR --hose HOSE_DIR
                         --out artefacts/eval/disc_dev0 [--mode guarded] [--kappa auto]
kappa (sigma scale) and nu are fitted by 5-fold cross-validation over cases (per predictor) unless
given; the fit maximises the mean log posterior of the truth on the training folds.
Writes per-case results (cases.tsv) and metrics.json (top-1, top-3, log-loss, ECE; paired
bootstrap of top-1 and log-loss differences between predictors).
"""
import argparse
import json
import os
import sys

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.chem import carbon_class  # noqa: E402
from shiftpred.graph import HeavyGraph  # noqa: E402
from shiftpred.scoring import assign, candidate_loglik, discrimination_metrics, posterior  # noqa: E402

GRID_K = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
_HOSE = None
_CS = None


def _hose_one(smi):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        return None
    out = []
    for a in m.GetAtoms():
        if a.GetSymbol() == "C":
            mu = _HOSE.predict_atom(m, a.GetIdx())[0]
            sc = _CS.get(carbon_class(a), _CS["_all"])
            out.append((mu, sc, a.GetTotalNumHs(), sc))
    return out
GRID_NU = [2.0, 4.0, 10.0]
GRID_T = [1.0, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0, 30.0]
GRID_EPS = [0.0, 0.01]
GRID_NORM = ["sum", "sqrt"]  # per-case evidence: plain sum, or sum * sqrt(15 / n_atoms) (correlated errors)
GRID_OFFSET = [False, True]  # candidate-wise median offset removal (E-019); chosen on the calibration problems
OFFSET_CLIP = 3.0


def _ailsa_case(args):
    db, case, cs = args
    from shiftpred.baselines.ailsa_tables import AilsaTables

    t = AilsaTables(db)
    tm = Chem.MolFromSmiles(case["candidates"][case["truth_index"]])
    t.set_exclusion(Chem.MolToInchiKey(tm).split("-")[0] if tm is not None else None)
    per = []
    for smi in case["candidates"]:
        m = Chem.MolFromSmiles(smi)
        if m is None:
            per.append(None)
            continue
        preds = []
        for a in m.GetAtoms():
            if a.GetSymbol() == "C":
                sc = cs.get(carbon_class(a), cs["_all"])
                preds.append((t.predict_atom(m, a.GetIdx())[0], sc, a.GetTotalNumHs(), sc))
        per.append(preds)
    return per


def file_predictions(path, cases, cs):
    """External predictions (e.g. JK19 on GPU): JSONL with per-case per-candidate [[atom, mu, sigma]]."""
    got = {}
    for line in open(path):
        d = json.loads(line)
        got[d["case"]] = d["preds"]
    out = []
    for case in cases:
        per = []
        for smi, pr in zip(case["candidates"], got.get(case["case"], [None] * len(case["candidates"]))):
            m = Chem.MolFromSmiles(smi)
            if m is None or pr is None:
                per.append(None)
                continue
            per.append([(mu, sg, m.GetAtomWithIdx(a).GetTotalNumHs(),
                         cs.get(carbon_class(m.GetAtomWithIdx(a)), cs["_all"])) for a, mu, sg in pr])
        out.append(per)
    return out


def cand_predictions(name, path, cases, solvents):
    """Return per case, per candidate: list of (mu, sigma_model, nH, sigma_class)."""
    out = []
    if name.startswith("fast"):
        from shiftpred.fast import FastPredictor, FastTable

        tp, csp = path.split("::")
        fp = FastPredictor(FastTable.load(tp))
        cs = json.load(open(csp))
        out = []
        for case in cases:
            per = []
            for smi in case["candidates"]:
                m = Chem.MolFromSmiles(smi)
                if m is None:
                    per.append(None)
                    continue
                r = fp.predict(HeavyGraph.from_rdkit(m))
                per.append([(r[a.GetIdx()]["shift_cppm"] / 100.0, r[a.GetIdx()]["sigma_cppm"] / 100.0,
                             a.GetTotalNumHs(), cs.get(carbon_class(a), cs["_all"]))
                            for a in m.GetAtoms() if a.GetSymbol() == "C"])
            out.append(per)
        return out
    if name.startswith("file"):
        fp, csp = path.split("::")
        return file_predictions(fp, cases, json.load(open(csp)))
    if name.startswith("ailsa"):
        from multiprocessing import Pool

        db, csp = path.split("::")
        cs = json.load(open(csp))
        with Pool(int(os.environ.get("NPROC", "16"))) as pool:
            return pool.map(_ailsa_case, [(db, c, cs) for c in cases], chunksize=1)
    if name.startswith("mpnn"):
        from shiftpred.predict import Predictor

        p = Predictor.load(path)
        cs = json.load(open(os.path.join(path if os.path.exists(os.path.join(path, "class_sigma.json"))
                                         else os.path.join(path, sorted(os.listdir(path))[0]), "class_sigma.json")))
    else:
        global _HOSE, _CS
        from multiprocessing import Pool

        from shiftpred.baselines.hose import HoseTable

        _HOSE = HoseTable.load(os.path.join(path, "hose_table.pkl"))
        _CS = json.load(open(os.path.join(path, "class_sigma.json")))
        with Pool(int(os.environ.get("NPROC", "16"))) as pool:
            for case in cases:
                out.append(pool.map(_hose_one, case["candidates"], chunksize=16))
        return out
    for case, solv in zip(cases, solvents):
        mols = [Chem.MolFromSmiles(s) for s in case["candidates"]]
        per = []
        if name.startswith("mpnn"):
            ok = [i for i, m in enumerate(mols) if m is not None]
            res = p.predict_many([HeavyGraph.from_rdkit(mols[i]) for i in ok], [solv] * len(ok))
            rmap = dict(zip(ok, res))
        for i, m in enumerate(mols):
            if m is None:
                per.append(None)
                continue
            preds = []
            for a in m.GetAtoms():
                if a.GetSymbol() != "C":
                    continue
                sc = cs.get(carbon_class(a), cs["_all"])
                if name.startswith("mpnn"):
                    r = rmap[i][a.GetIdx()]
                    preds.append((r["shift"], r["sigma"], a.GetTotalNumHs(), sc))
                else:
                    mu, rad, n, sd = p.predict_atom(m, a.GetIdx())
                    preds.append((mu, sc, a.GetTotalNumHs(), sc))
            per.append(preds)
        out.append(per)
    return out


def pair_arrays(case, per):
    """Assignment does not depend on kappa/nu: compute it once per candidate."""
    out = []
    for preds in per:
        if preds is None:
            out.append(None)
            continue
        pairs = assign([tuple(x) for x in case["peaks"]], preds)
        out.append(np.array([(p[0] - p[1], p[2], p[3]) for p in pairs], float))
    return out


def case_logliks(arrs, kappa, nu, mode, eps=0.0, norm="sum", offset=False):
    from shiftpred.scoring import t_logpdf

    ll = []
    for a in arrs:
        if a is None or not len(a):
            ll.append(-1e9)
            continue
        e, sm, sc = a[:, 0], kappa * a[:, 1], kappa * a[:, 2]
        if offset:
            e = e - float(np.clip(np.median(e), -OFFSET_CLIP, OFFSET_CLIP))
        if mode == "class":
            v = t_logpdf(e, sc, nu)
        elif mode == "model":
            v = t_logpdf(e, sm, nu)
        elif mode == "mae":
            v = -np.abs(e) / kappa
        else:
            v = np.minimum(t_logpdf(e, sc, nu), t_logpdf(e, sm, nu))
        if eps > 0:
            # background component: a grossly wrong carbon costs at most -log(eps/200)
            v = np.logaddexp(np.log1p(-eps) + v, np.log(eps / 200.0))
        tot = float(v.sum())
        if norm == "sqrt":
            tot *= np.sqrt(15.0 / max(1, len(v)))
        ll.append(tot)
    return np.array(ll)


def fit(cases, arrs, idx, mode):
    """Grid search of sigma scale kappa, Student-t nu, background eps, evidence normalisation,
    candidate offset removal and posterior temperature T (log-posterior of the truth summed over
    the given problems)."""
    best = None
    for k in GRID_K:
        for nu in GRID_NU:
            for eps in GRID_EPS:
                for norm in GRID_NORM:
                    for off in GRID_OFFSET:
                        lls = {i: case_logliks(arrs[i], k, nu, mode, eps, norm, off) for i in idx}
                        for T in GRID_T:
                            s = 0.0
                            for i in idx:
                                p = posterior(lls[i] / T)
                                s += np.log(max(p[cases[i]["truth_index"]], 1e-12))
                            if best is None or s > best[0]:
                                best = (s, k, nu, T, eps, norm, off)
    return best[1:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", action="append", required=True)
    ap.add_argument("--mpnn", action="append", default=[])
    ap.add_argument("--hose", default=None)
    ap.add_argument("--fast", default=None, help="TABLE.spft::CLASS_SIGMA_JSON")
    ap.add_argument("--pred-file", action="append", default=[], help="NAME::PREDS.jsonl::CLASS_SIGMA_JSON")
    ap.add_argument("--ailsa", default=None, help="DB_PATH::CLASS_SIGMA_JSON (today's AILSA tables, self-hits removed)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="guarded")
    ap.add_argument("--solvent-map", default=None, help="TSV case<TAB>solvent")
    ap.add_argument("--calib", default=None, help="calibration decoy problems (JSONL): fit posterior parameters "
                    "on these once and apply them to all cases (instead of CV over the test cases)")
    ap.add_argument("--no-offset", action="store_true", help="protocol before E-019 (no offset option)")
    a = ap.parse_args()
    if a.no_offset:
        GRID_OFFSET[:] = [False]
    os.makedirs(a.out, exist_ok=True)
    cases = [json.loads(l) for f in a.cases for l in open(f)]
    smap = {}
    if a.solvent_map:
        for l in open(a.solvent_map):
            f = l.split()
            if len(f) >= 2:
                smap[f[0]] = f[1]
    from shiftpred.gold.process import canonical_solvent

    solvents = [canonical_solvent(c.get("solvent") or smap.get(c["case"], "")) for c in cases]
    predictors = [("mpnn:" + "/".join(p.rstrip("/").split("/")[-2:]), p) for p in a.mpnn]
    if a.hose:
        predictors.append(("hose:" + os.path.basename(a.hose.rstrip("/")), a.hose))
    if a.ailsa:
        predictors.append(("ailsa:tables_loo", a.ailsa))
    if a.fast:
        predictors.append(("fast:table", a.fast))
    for pf in a.pred_file:
        nm, fp, csp = pf.split("::")
        predictors.append(("file:" + nm, fp + "::" + csp))
    rng = np.random.default_rng(0)
    folds = rng.permutation(len(cases)) % 5
    results, metrics = {}, {"n_cases": len(cases), "by_predictor": {}, "paired": {}}
    calib = [json.loads(l) for l in open(a.calib)] if a.calib else None
    for name, path in predictors:
        per = cand_predictions(name, path, cases, solvents)
        arrs = [pair_arrays(c, pp) for c, pp in zip(cases, per)]
        post = [None] * len(cases)
        params = []
        if calib is not None:
            cs_solv = [canonical_solvent(c.get("solvent") or "") for c in calib]
            cper = cand_predictions(name, path, calib, cs_solv)
            carrs = [pair_arrays(c, pp) for c, pp in zip(calib, cper)]
            k, nu, T, eps, norm, off = fit(calib, carrs, list(range(len(calib))), a.mode)
            params.append((k, nu, T, eps, norm, off))
            post = [posterior(case_logliks(arrs[i], k, nu, a.mode, eps, norm, off) / T) for i in range(len(cases))]
        for f in (range(5) if calib is None else []):
            tr = [i for i in range(len(cases)) if folds[i] != f]
            k, nu, T, eps, norm, off = fit(cases, arrs, tr, a.mode)
            params.append((k, nu, T, eps, norm, off))
            for i in range(len(cases)):
                if folds[i] == f:
                    post[i] = posterior(case_logliks(arrs[i], k, nu, a.mode, eps, norm, off) / T)
        dm = discrimination_metrics([(post[i], cases[i]["truth_index"]) for i in range(len(cases))])
        results[name] = dm
        metrics["by_predictor"][name] = {k: v for k, v in dm.items() if not k.startswith("per_case")} | {
            "cv_params": params}
        print(name, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics["by_predictor"][name].items()
                     if k != "cv_params"}, params, flush=True)
    names = [n for n, _ in predictors]
    for i, na in enumerate(names):
        for nb in names[i + 1:]:
            t1 = np.array(results[na]["per_case_top1"]) - np.array(results[nb]["per_case_top1"])
            ll = np.array(results[na]["per_case_logloss"]) - np.array(results[nb]["per_case_logloss"])
            bs_t, bs_l = [], []
            for _ in range(4000):
                pk = rng.integers(0, len(cases), len(cases))
                bs_t.append(t1[pk].mean())
                bs_l.append(ll[pk].mean())
            metrics["paired"][f"{na} - {nb}"] = {
                "top1_diff": float(t1.mean()), "top1_diff_ci": [float(np.percentile(bs_t, 2.5)), float(np.percentile(bs_t, 97.5))],
                "logloss_diff": float(ll.mean()), "logloss_diff_ci": [float(np.percentile(bs_l, 2.5)), float(np.percentile(bs_l, 97.5))],
                "discordant": [int((t1 > 0).sum()), int((t1 < 0).sum())]}
            print(f"{na} - {nb}", metrics["paired"][f"{na} - {nb}"], flush=True)
    with open(os.path.join(a.out, "cases.tsv"), "w") as fh:
        fh.write("case\tsource\tn_candidates\t" + "\t".join(f"{n}_top1\t{n}_logloss" for n in names) + "\n")
        for i, c in enumerate(cases):
            fh.write(f"{c['case']}\t{c['source']}\t{len(c['candidates'])}\t" + "\t".join(
                f"{results[n]['per_case_top1'][i]}\t{results[n]['per_case_logloss'][i]:.4f}" for n in names) + "\n")
    json.dump(metrics, open(os.path.join(a.out, "metrics.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
