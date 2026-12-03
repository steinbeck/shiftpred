"""Per-atom uncertainty: conformal calibration per carbon class and support flags.

The network supplies a Student-t scale per atom (and, for ensembles, the member spread combined into
sigma). Split-conformal calibration per fine carbon class on a held-out calibration split turns
sigma into calibrated central intervals: q_c(level) is the ceil((n+1)*level)/n empirical quantile of
|y - mu| / sigma among calibration atoms of class c; the interval is mu +/- q_c * sigma. Classes with
fewer than MIN_N calibration atoms use the pooled quantile.
"""
from __future__ import annotations

import json
import math

import numpy as np

MIN_N = 200


def fit_conformal(classes, y, mu, sigma, levels=(0.5, 0.8, 0.9, 0.95)):
    classes = np.asarray(classes)
    z = np.abs(np.asarray(y) - np.asarray(mu)) / np.asarray(sigma)

    def q(v, level):
        n = len(v)
        k = min(n, math.ceil((n + 1) * level))
        return float(np.sort(v)[k - 1])

    out = {"levels": list(levels), "pooled": {str(l): q(z, l) for l in levels}, "by_class": {}, "n": {}}
    # Mondrian keys "class|bin" also get plain-class fallbacks
    plain = np.array([c.split("|")[0] for c in classes])
    for c in sorted(set(plain)):
        v = z[plain == c]
        if len(v) >= MIN_N:
            out["by_class"][c] = {str(l): q(v, l) for l in levels}
    for c in sorted(set(classes)):
        v = z[classes == c]
        out["n"][c] = int(len(v))
        if len(v) >= MIN_N:
            out["by_class"][c] = {str(l): q(v, l) for l in levels}
    return out


def interval(cal: dict, cls: str, mu: float, sigma: float, level: float = 0.9):
    """Central interval; cal['scale'] (default 1) rescales all quantiles (two-population calibration)."""
    qd = cal["by_class"].get(cls)
    if qd is None and "|" in cls:
        qd = cal["by_class"].get(cls.split("|")[0])
    if qd is None:
        qd = cal["pooled"]
    qv = qd[str(level)] * cal.get("scale", 1.0)
    return mu - qv * sigma, mu + qv * sigma


def coverage(cal, classes, y, mu, sigma, level=0.9):
    lo_hi = [interval(cal, c, m, s, level) for c, m, s in zip(classes, mu, sigma)]
    inside = [lo <= yy <= hi for (lo, hi), yy in zip(lo_hi, y)]
    return float(np.mean(inside)) if inside else float("nan")


def save(cal, path):
    json.dump(cal, open(path, "w"), indent=1)


def load(path):
    return json.load(open(path))
