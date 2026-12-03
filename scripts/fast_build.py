#!/usr/bin/env python3
"""Distil the accurate tier into the fast tier's integer-keyed table (ponder).

Corpus: SMILES files given on the command line (training molecules, COCONUT structures, random Surge
isomers of training formulas). Every structure whose InChIKey first block appears in any evaluation
set (EXCLUDE files: gold, revisions, 4b candidate sets incl. decoys) is skipped, so the fast tier is
never distilled on evaluation structures.
For each carbon of each corpus molecule the teacher (accurate-tier ensemble) predicts mu and sigma;
the carbon's fast keys at r = 0..R accumulate (sum mu, sum mu^2, sum sigma^2, n). Table value =
round(mean mu * 100) (0.01 ppm), sigma = sqrt(var(mu) + mean sigma^2) * 100.

  fast_build.py --teacher MODEL_DIR --out table.spft --exclude A.ik1 [--exclude ...] corpus1.smi ...
"""
import argparse
import os
import sys
from collections import defaultdict
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))

TEACHER = None
EXCL = None
RMAX = None


def init(teacher_dir, excl, rmax):
    global TEACHER, EXCL, RMAX
    import torch

    torch.set_num_threads(1)
    from shiftpred.predict import Predictor

    TEACHER = Predictor.load(teacher_dir)
    EXCL = excl
    RMAX = rmax


def work(smiles_chunk):
    from rdkit import Chem, RDLogger

    from shiftpred.fast import perceive, wl_keys
    from shiftpred.graph import HeavyGraph

    RDLogger.DisableLog("rdApp.*")
    acc = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    graphs, n_skip = [], 0
    for s in smiles_chunk:
        m = Chem.MolFromSmiles(s)
        if m is None or m.GetNumAtoms() > 120:
            n_skip += 1
            continue
        try:
            k = Chem.MolToInchiKey(m).split("-")[0]
        except Exception:  # noqa: BLE001
            n_skip += 1
            continue
        if k in EXCL:
            n_skip += 1
            continue
        graphs.append(HeavyGraph.from_rdkit(m))
    if not graphs:
        return {}, n_skip, 0
    preds = TEACHER.predict_many(graphs, [None] * len(graphs))
    for g, pr in zip(graphs, preds):
        inv, nbrs, status, is_c = perceive(g)
        keys = wl_keys(inv, nbrs, RMAX)
        for i in range(g.n):
            if not is_c[i] or g.ids[i] not in pr:
                continue
            mu, sg = pr[g.ids[i]]["shift"], pr[g.ids[i]]["sigma"]
            for r in range(RMAX + 1):
                e = acc[(r, keys[r][i])]
                e[0] += mu
                e[1] += mu * mu
                e[2] += sg * sg
                e[3] += 1
    return dict(acc), n_skip, len(graphs)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--exclude", action="append", default=[])
    ap.add_argument("--rmax", type=int, default=6)
    ap.add_argument("--procs", type=int, default=32)
    ap.add_argument("corpus", nargs="+")
    a = ap.parse_args()
    excl = set()
    for f in a.exclude:
        excl |= {l.strip() for l in open(f) if l.strip()}
    smiles = []
    for f in a.corpus:
        smiles += [l.split()[0] for l in open(f) if l.strip()]
    smiles = sorted(set(smiles))
    print("corpus", len(smiles), "exclusion ik1", len(excl), flush=True)
    chunks = [smiles[i:i + 500] for i in range(0, len(smiles), 500)]
    total = defaultdict(lambda: [0.0, 0.0, 0.0, 0])
    used = skipped = 0
    with Pool(a.procs, initializer=init, initargs=(a.teacher, excl, a.rmax)) as pool:
        for k, (acc, ns, nu) in enumerate(pool.imap_unordered(work, chunks)):
            skipped += ns
            used += nu
            for key, v in acc.items():
                t = total[key]
                t[0] += v[0]; t[1] += v[1]; t[2] += v[2]; t[3] += v[3]
            if k % 50 == 0:
                print(f"chunks {k}/{len(chunks)} used {used} skipped {skipped} keys {len(total)}", flush=True)
    from shiftpred.fast import FastTable

    entries = {}
    for (r, key), (s, s2, sg2, n) in total.items():
        mean = s / n
        var = max(0.0, s2 / n - mean * mean)
        entries[(r, key)] = (int(round(mean * 100)), int(round(np.sqrt(var + sg2 / n) * 100)), int(n))
    FastTable(entries, a.rmax).save(a.out)
    print("molecules used", used, "skipped", skipped, "entries", len(entries),
          "by radius", np.bincount([r for r, _ in entries], minlength=a.rmax + 1).tolist())


if __name__ == "__main__":
    main()
