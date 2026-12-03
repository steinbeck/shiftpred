#!/usr/bin/env python3
"""Combine member predictions into an ensemble directory.
  ensemble_preds.py ENS_DIR MEMBER_DIR [MEMBER_DIR ...]
Symlinks members into ENS_DIR/<name>/ (Predictor.load treats a dir of member dirs as an ensemble)
and writes ENS_DIR/preds_{valid,test}.tsv with mean mu and sigma = sqrt(mean sigma^2 + var mu)."""
import collections, os, sys
import numpy as np
ens, members = sys.argv[1], sys.argv[2:]
os.makedirs(ens, exist_ok=True)
for m in members:
    link = os.path.join(ens, os.path.basename(m.rstrip("/")))
    if not os.path.exists(link):
        os.symlink(os.path.abspath(m), link)
for sp in ("valid", "test"):
    acc = collections.defaultdict(list)
    for m in members:
        f = os.path.join(m, f"preds_{sp}.tsv")
        if not os.path.exists(f):
            continue
        for line in open(f):
            if line.startswith("rec_id"):
                continue
            rid, a, y, mu, s = line.rstrip("\n").split("\t")
            acc[(rid, int(a))].append((float(y), float(mu), float(s)))
    with open(os.path.join(ens, f"preds_{sp}.tsv"), "w") as out:
        out.write("rec_id\tatom\ty\tmu\tsigma\n")
        for (rid, a), v in acc.items():
            v = np.array(v)
            out.write("%s\t%d\t%.3f\t%.3f\t%.3f\n" % (rid, a, v[0, 0], v[:, 1].mean(),
                                                     np.sqrt((v[:, 2] ** 2).mean() + v[:, 1].var())))
    if acc:
        e = np.array([abs(np.mean([x[1] for x in v]) - v[0][0]) for v in acc.values()])
        print(sp, "ensemble MAE", round(float(e.mean()), 4), "n atoms", len(e))
