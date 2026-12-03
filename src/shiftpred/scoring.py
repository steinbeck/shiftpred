"""DP4-style scoring of candidate structures against a measured 13C peak list.

Assignment: experimental peaks and predicted carbons are paired within classes of equal H count
(when multiplicities are known) by sorting (the DP4 convention); unequal class sizes or unknown
multiplicities fall back to a minimum-cost bipartite matching.

Per-atom log-likelihood: Student-t with nu degrees of freedom and scale kappa*sigma.
Monotonicity rule (consumer contract): a wider predicted sigma must never improve a candidate's
score. mode='guarded' therefore uses min(loglik(e; s_class), loglik(e; s_model)) per atom, which is
never above the class-sigma score and only becomes lower when the model is confident and wrong;
mode='class' uses the class sigma only; mode='model' uses the model sigma (NOT contract-safe,
for comparison only).
Posterior over a candidate set: softmax of the summed log-likelihoods.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import gammaln


def t_logpdf(e, s, nu):
    z = e / s
    return (gammaln((nu + 1) / 2) - gammaln(nu / 2) - 0.5 * math.log(nu * math.pi)
            - np.log(s) - (nu + 1) / 2 * np.log1p(z * z / nu))


def assign(exp, pred):
    """exp: list of (shift, nH or None); pred: list of (mu, sigma, nH, sigma_class).
    Returns list of (exp_shift, mu, sigma, sigma_class) pairs (one per experimental peak that
    could be matched)."""
    pairs = []
    if exp and all(h is not None for _, h in exp) and all(p[2] is not None for p in pred):
        classes = sorted({h for _, h in exp} | {p[2] for p in pred})
        ok = all(sum(1 for _, h in exp if h == c) == sum(1 for p in pred if p[2] == c) for c in classes)
        if ok:
            for c in classes:
                e = sorted(x for x, h in exp if h == c)
                p = sorted((q for q in pred if q[2] == c), key=lambda q: q[0])
                pairs += [(x, q[0], q[1], q[3]) for x, q in zip(e, p)]
            return pairs
    # fallback: bipartite matching on |delta| with H-count mismatch penalised
    E = np.array([x for x, _ in exp])
    M = np.array([q[0] for q in pred])
    cost = np.abs(E[:, None] - M[None, :])
    for i, (_, h) in enumerate(exp):
        for j, q in enumerate(pred):
            if h is not None and q[2] is not None and h != q[2]:
                cost[i, j] += 1000.0
    r, c = linear_sum_assignment(cost)
    return [(float(E[i]), pred[j][0], pred[j][1], pred[j][3]) for i, j in zip(r, c)]


def candidate_loglik(pairs, nu=4.0, kappa=1.0, mode="guarded", floor=0.0):
    if not pairs:
        return -1e9
    e = np.array([p[0] - p[1] for p in pairs])
    sm = np.sqrt((kappa * np.array([p[2] for p in pairs])) ** 2 + floor ** 2)
    sc = np.sqrt((kappa * np.array([p[3] for p in pairs])) ** 2 + floor ** 2)
    if mode == "class":
        ll = t_logpdf(e, sc, nu)
    elif mode == "model":
        ll = t_logpdf(e, sm, nu)
    else:
        ll = np.minimum(t_logpdf(e, sc, nu), t_logpdf(e, sm, nu))
    return float(ll.sum())


def posterior(logliks):
    x = np.array(logliks, float)
    x = x - x.max()
    p = np.exp(x)
    return p / p.sum()


def mae_score(pairs):
    return float(np.mean([abs(p[0] - p[1]) for p in pairs])) if pairs else 1e9


def discrimination_metrics(cases):
    """cases: list of (posterior array, truth index). Returns top1, top3, log-loss, ECE, n."""
    top1 = top3 = 0
    ll = []
    conf, correct = [], []
    for p, t in cases:
        order = np.argsort(-p)
        rank = int(np.where(order == t)[0][0])
        # ties at the maximum are shared fairly (expected top-1 under random tie breaking)
        tied = np.isclose(p, p.max(), rtol=0, atol=1e-12)
        top1 += (1.0 / tied.sum()) if tied[t] else 0.0
        top3 += rank < 3
        ll.append(-math.log(max(p[t], 1e-12)))
        conf.append(float(p[order[0]]))
        correct.append((1.0 / tied.sum()) if tied[t] else 0.0)
    conf, correct = np.array(conf), np.array(correct, float)
    bins = np.linspace(0, 1, 11)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.mean() * abs(conf[m].mean() - correct[m].mean())
    n = len(cases)
    return {"n": n, "top1": top1 / n if n else float("nan"), "top3": top3 / n if n else float("nan"),
            "logloss": float(np.mean(ll)) if ll else float("nan"), "ece": float(ece),
            "mean_top1_confidence": float(conf.mean()) if n else float("nan"),
            "per_case_logloss": ll, "per_case_top1": [float(x) for x in correct]}  # fractional on ties


def calibrated_loglik(pairs, kappa: float, nu: float, eps: float = 0.0, norm: str = "sum",
                      mode: str = "guarded", offset: bool = False) -> float:
    """Candidate evidence exactly as in the evaluation (scripts/eval_discrimination.py, E-011):
    per-carbon Student-t log density with scale kappa*sigma (guarded: the worse of model sigma and
    class sigma, so a wide sigma never helps), optional background component eps, and evidence
    normalisation 'sqrt' (sum * sqrt(15 / n_carbons)) for correlated errors within a molecule."""
    if not pairs:
        return -1e9
    e = np.array([p[0] - p[1] for p in pairs], float)
    sm = kappa * np.array([p[2] for p in pairs], float)
    sc = kappa * np.array([p[3] for p in pairs], float)
    if offset:  # candidate-wise referencing offset removed (E-019), clipped to +-3 ppm
        e = e - float(np.clip(np.median(e), -3.0, 3.0))
    if mode == "class":
        v = t_logpdf(e, sc, nu)
    elif mode == "model":
        v = t_logpdf(e, sm, nu)
    else:
        v = np.minimum(t_logpdf(e, sc, nu), t_logpdf(e, sm, nu))
    if eps > 0:
        v = np.logaddexp(np.log1p(-eps) + v, np.log(eps / 200.0))
    tot = float(v.sum())
    if norm == "sqrt":
        tot *= math.sqrt(15.0 / max(1, len(v)))
    return tot


def rank_candidates(peaks, candidates, params: dict):
    """Posterior over candidate structures for one observed 13C peak list.

    peaks: [(shift, n_H or None), ...]; candidates: per candidate a list of per-carbon
    (mu, sigma_model, n_H, sigma_class) or None (unparsable candidate); params: the shipped
    scoring.json (kappa, nu, T, eps, norm), fitted once on independent calibration decoys.
    Returns (posterior array, log-evidence array)."""
    ll = np.array([calibrated_loglik(assign(peaks, c), params["kappa"], params["nu"], params.get("eps", 0.0),
                                     params.get("norm", "sum"), params.get("mode", "guarded"), params.get("offset", False))
                   if c else -1e9 for c in candidates])
    return posterior(ll / params.get("T", 1.0)), ll
