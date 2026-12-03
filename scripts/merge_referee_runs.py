#!/usr/bin/env python3
"""Merge per-case results of several eval_discrimination.py runs (ponder): runs on disjoint case sets
add rows, runs on the same cases with other predictors add columns (rows are keyed by case id).

Every run used the same calibration problems, so each predictor's posterior parameters are the same
in every run; cases are independent. Output: OUTDIR/cases.tsv (union of rows; a predictor absent from
a run stays empty there) and OUTDIR/metrics.json with per-predictor n / top-1 / log-loss over the rows
that have it, ECE per run (ECE needs posteriors, which cases.tsv does not hold), and paired
differences with a case bootstrap on the rows both predictors share.

  merge_referee_runs.py OUTDIR RUN_DIR [RUN_DIR ...]
"""
import csv
import json
import os
import sys

import numpy as np


def main():
    out, runs = sys.argv[1], sys.argv[2:]
    os.makedirs(out, exist_ok=True)
    import collections

    byc, names, ece = collections.OrderedDict(), [], {}
    for d in runs:
        rr = list(csv.DictReader(open(os.path.join(d, "cases.tsv")), delimiter="\t"))
        m = json.load(open(os.path.join(d, "metrics.json")))
        for n, v in m["by_predictor"].items():
            ece.setdefault(n, {})[os.path.basename(os.path.dirname(d.rstrip("/"))) + "/" + os.path.basename(d.rstrip("/"))] = {
                "n": v["n"], "ece": v["ece"], "top1": v["top1"], "logloss": v["logloss"], "params": v.get("cv_params")}
            if n not in names:
                names.append(n)
        for r in rr:
            byc.setdefault(r["case"], {}).update({k: v for k, v in r.items() if v != ""})
    rows = list(byc.values())
    cols = ["case", "source", "n_candidates"] + [f"{n}_{k}" for n in names for k in ("top1", "logloss")]
    with open(os.path.join(out, "cases.tsv"), "w") as fh:
        fh.write("\t".join(cols) + "\n")
        for r in rows:
            fh.write("\t".join(str(r.get(c, "")) for c in cols) + "\n")
    met = {"n_cases": len(rows), "runs": runs, "by_predictor": {}, "paired": {}, "by_source": {}}
    for n in names:
        v = [r for r in rows if r.get(f"{n}_top1", "") != ""]
        met["by_predictor"][n] = {"n": len(v), "top1": float(np.mean([float(r[f"{n}_top1"]) for r in v])),
                                  "logloss": float(np.mean([float(r[f"{n}_logloss"]) for r in v])),
                                  "ece_by_run": ece[n]}
        for src in sorted({r["source"] for r in v}):
            vs = [r for r in v if r["source"] == src]
            met["by_source"].setdefault(src, {})[n] = {"n": len(vs), "top1": float(np.mean([float(r[f"{n}_top1"]) for r in vs])),
                                                       "logloss": float(np.mean([float(r[f"{n}_logloss"]) for r in vs]))}
    rng = np.random.default_rng(0)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            v = [r for r in rows if r.get(f"{a}_top1", "") != "" and r.get(f"{b}_top1", "") != ""]
            t1 = np.array([float(r[f"{a}_top1"]) - float(r[f"{b}_top1"]) for r in v])
            ll = np.array([float(r[f"{a}_logloss"]) - float(r[f"{b}_logloss"]) for r in v])
            bt, bl = [], []
            for _ in range(4000):
                k = rng.integers(0, len(v), len(v))
                bt.append(t1[k].mean())
                bl.append(ll[k].mean())
            met["paired"][f"{a} - {b}"] = {
                "n": len(v), "top1_diff": float(t1.mean()), "top1_diff_ci": [float(np.percentile(bt, 2.5)), float(np.percentile(bt, 97.5))],
                "logloss_diff": float(ll.mean()), "logloss_diff_ci": [float(np.percentile(bl, 2.5)), float(np.percentile(bl, 97.5))],
                "discordant": [int((t1 > 0).sum()), int((t1 < 0).sum())]}
    json.dump(met, open(os.path.join(out, "metrics.json"), "w"), indent=1)
    for k, v in met["paired"].items():
        print(k, {kk: (round(vv, 3) if isinstance(vv, float) else ([round(x, 3) for x in vv] if isinstance(vv, list) else vv))
                  for kk, vv in v.items()})


if __name__ == "__main__":
    main()
