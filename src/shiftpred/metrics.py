"""Error metrics with compound-cluster bootstrap CIs and paired comparisons."""
from __future__ import annotations

import numpy as np


def per_molecule(groups, err):
    """groups: array of molecule ids per atom; err: abs errors. Returns (ids, mae_per_mol, max_per_mol)."""
    ids, inv = np.unique(groups, return_inverse=True)
    n = np.bincount(inv)
    mae = np.bincount(inv, weights=err) / n
    mx = np.full(len(ids), -np.inf)
    np.maximum.at(mx, inv, err)
    return ids, mae, mx, n


def summary(groups, err, n_boot: int = 2000, seed: int = 0):
    """Atom-weighted MAE, P95, mean worst carbon per molecule, with cluster-bootstrap 95% CIs."""
    groups = np.asarray(groups)
    err = np.asarray(err, float)
    ids, mae_m, max_m, n_m = per_molecule(groups, err)
    sum_m = mae_m * n_m
    rng = np.random.default_rng(seed)
    order = np.argsort(groups, kind="stable")
    g_sorted = groups[order]
    starts = np.searchsorted(g_sorted, ids)
    ends = np.r_[starts[1:], len(g_sorted)]
    out = {"n_molecules": int(len(ids)), "n_atoms": int(len(err)),
           "mae": float(err.mean()), "p95": float(np.percentile(err, 95)),
           "worst_carbon_mean": float(max_m.mean()), "rmse": float(np.sqrt((err ** 2).mean()))}
    bs = {"mae": [], "p95": [], "worst_carbon_mean": []}
    e_sorted = err[order]
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        bs["mae"].append(sum_m[pick].sum() / n_m[pick].sum())
        bs["worst_carbon_mean"].append(max_m[pick].mean())
        idx = np.concatenate([np.arange(starts[i], ends[i]) for i in pick[: min(len(pick), 400)]])
        bs["p95"].append(np.percentile(e_sorted[idx], 95))
    for k, v in bs.items():
        out[k + "_ci"] = [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    return out


def paired(groups, err_a, err_b, n_boot: int = 4000, seed: int = 1):
    """Difference A - B (negative = A better) for MAE, P95 and worst carbon; cluster bootstrap CI."""
    groups = np.asarray(groups)
    err_a, err_b = np.asarray(err_a, float), np.asarray(err_b, float)
    ids, ma, xa, n = per_molecule(groups, err_a)
    _, mb, xb, _ = per_molecule(groups, err_b)
    sa, sb = ma * n, mb * n
    order = np.argsort(groups, kind="stable")
    g_sorted = groups[order]
    starts = np.searchsorted(g_sorted, ids)
    ends = np.r_[starts[1:], len(g_sorted)]
    ea, eb = err_a[order], err_b[order]
    rng = np.random.default_rng(seed)
    d = {"mae": [], "worst_carbon_mean": [], "p95": []}
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        d["mae"].append((sa[pick].sum() - sb[pick].sum()) / n[pick].sum())
        d["worst_carbon_mean"].append(xa[pick].mean() - xb[pick].mean())
        idx = np.concatenate([np.arange(starts[i], ends[i]) for i in pick[: min(len(pick), 400)]])
        d["p95"].append(np.percentile(ea[idx], 95) - np.percentile(eb[idx], 95))
    out = {"mae_diff": float(err_a.mean() - err_b.mean()),
           "worst_carbon_diff": float(xa.mean() - xb.mean()),
           "p95_diff": float(np.percentile(err_a, 95) - np.percentile(err_b, 95))}
    for k, v in d.items():
        lo, hi = float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))
        out[k + "_diff_ci"] = [lo, hi]
        out[k + "_ci_excludes_zero"] = bool(hi < 0 or lo > 0)
    return out
