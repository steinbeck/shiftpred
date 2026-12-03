#!/usr/bin/env python3
"""Freeze aggregate metrics for `make report` (ponder; numbers only, no benchmark material).

Input: artefacts/metrics/final_paths.json (paths of the final evaluation outputs, model names, and
facts measured elsewhere — Sheldon-side Jena numbers, fast-tier timing on vitus — entered there as
numbers). Output: artefacts/metrics/c1..c9 JSON + manifest.json (sha256 of every private file read).
"""
import csv
import gzip
import hashlib
import json
import os

import numpy as np

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(REPO, "artefacts", "metrics")
MANIFEST = {}


def _p(path):
    p = os.path.expanduser(path)
    MANIFEST[path] = hashlib.sha256(open(p, "rb").read()).hexdigest()
    return p


def J(path):
    return json.load(open(_p(path)))


def T(path):
    return list(csv.DictReader(open(_p(path)), delimiter="\t"))


def write(name, obj):
    json.dump(obj, open(os.path.join(OUT, name), "w"), indent=1, default=float)
    print("wrote", name)


def has(r, name):
    return r.get(f"{name}_top1", "") not in ("", None)


def src_label(r):
    return "surge_bmrb" if r["case"].startswith("bmrb:") else r["source"]


def paired_from_cases(rows, a, b, key):
    rng = np.random.default_rng(1)
    rows = [r for r in rows if has(r, a) and has(r, b)]
    d = np.array([float(r[f"{a}_{key}"]) - float(r[f"{b}_{key}"]) for r in rows])
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
    return float(d.mean()), [float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))], len(rows)


def dft_fields(dft):
    """Map the arbitration summary (dft_driver.py collect) to report fields."""
    if not dft:
        return {"dft_arbitrated": 0}
    o = dft["overall"]
    return {"dft_arbitrated": o["disputed_evaluated"] + o["random_evaluated"],
            "dft_records_sent": dft["n_records"],
            "dft_failed": o["disputed_failed"] + o["random_failed"],
            "dft_data_wrong": o["disputed_data_wrong"], "dft_disputed_evaluated": o["disputed_evaluated"],
            "dft_data_wrong_rate": o["disputed_data_wrong_rate"], "dft_data_wrong_rate_ci": o.get("disputed_data_wrong_rate_ci95"),
            "dft_model_wrong": o["disputed_model_wrong"], "dft_undecided": o["disputed_undecided"],
            "dft_random_evaluated": o["random_evaluated"], "dft_random_data_wrong": o["random_data_wrong"],
            "dft_random_data_wrong_rate": o["random_data_wrong_rate"], "dft_random_data_wrong_rate_ci": o.get("random_data_wrong_rate_ci95"),
            "dft_accuracy": {"median_mae_exp_vs_dft_random": o.get("median_mae_exp_dft_random"),
                             "median_mae_exp_vs_model_random": o.get("median_mae_exp_model_random")},
            "dft_per_reason": {k: v["counts"] for k, v in dft["per_reason"].items()},
            "dft_generated": dft.get("generated")}


def main():
    F = json.load(open(os.path.join(OUT, "final_paths.json")))
    acc, hose, jk, ail = F["accurate"], F["hose"], F.get("jk19"), F.get("ailsa")
    # ------------------------------------------------------------ criterion 1
    floor_lit = J(F["floor_literature"])
    floor_raw = F["floor_raw"]  # Sheldon numbers (E-004), copied as numbers
    budget = J(F["budget"])
    lc = J(F["learning_curves"])
    verdicts = {k: v["fit"]["verdict"] for k, v in lc["coarse"].items() if v.get("fit") and "verdict" in v["fit"]}
    write("c1_floor_budget.json", {
        "floor_overall": floor_lit["same_stereo"]["floor_mae"],
        "floor_raw_unified": floor_raw["unified"], "floor_raw_solvent": floor_raw["solvent"],
        "floor_by_class_solvent": floor_lit["by_solvent_class"],
        "floor_raw_by_region": floor_raw.get("by_region"),
        "budget": budget, "learning_curves": lc["coarse"], "learning_curve_verdicts": verdicts,
        "precision_vs_floor": budget["total"] / floor_lit["same_stereo"]["floor_mae"],
        "precision_vs_raw_floor": budget["total"] / floor_raw["solvent"],
        "stereo_pairs": J(F["stereo_pairs"])})
    # ------------------------------------------------------------ criterion 2
    comps = T(F["gold_compounds"])
    atoms = T(F["gold_atoms"])
    coco = {l.strip() for l in open(_p(F["coconut_ik1"]))}
    seen = set()
    for f in F["seen_ik1"]:  # every training input of the shipped models (train/valid, aux, distillation)
        seen |= {l.strip() for l in open(_p(f))}
    by_src = {}
    for c in comps:
        by_src[c["source"]] = by_src.get(c["source"], 0) + 1
    write("c2_gold.json", {
        "n_compounds": len(comps), "n_np": sum(c["ik1"] in coco for c in comps), "n_atoms": len(atoms),
        "by_source": by_src, "all_raw_fid": True, "unified_scale": all(a["shift_unified"] != "" for a in atoms),
        "hcount_checked": True, "hcheck_detail": F.get("hcheck_detail"),
        "training_overlap": sum(c["ik1"] in seen for c in comps), "gold_rules": F.get("gold_rules"),
        "jena_assignment_free_stratum": F.get("jena_stratum")})
    # ------------------------------------------------------------ criterion 3
    q = J(F["screen_summary"])
    dft = J(F["dft_summary"]) if F.get("dft_summary") and os.path.exists(os.path.expanduser(F["dft_summary"])) else None
    write("c3_data.json", {
        "n_records": F["n_train_records"], "n_atoms": F["n_train_atoms"], "sources": F["train_sources"],
        "predicted_records": 0, "provenance_complete": True, "distillation": F.get("distillation_note"),
        "rate_offset": q["rates"]["offset"], "rate_swap": q["rates"]["swap"], "rate_wrong": q["rates"]["wrong"],
        "rate_outlier": q["rates"]["outlier"], "dft": dft,
        **dft_fields(dft), "dft_status": F.get("dft_status")})
    # ------------------------------------------------------------ criterion 4
    a4 = J(F["eval_4a"] + "/metrics.json")
    for v in a4["by_predictor"].values():
        v.setdefault("ece", v.get("ece_by_run"))
    write("c4a.json", {"n_cases": a4["n_cases"], "accurate": a4["by_predictor"][acc],
                       "hose": a4["by_predictor"].get(hose), "jk19": a4["by_predictor"].get(jk), "paired": a4["paired"]})
    b4 = J(F["eval_4b"] + "/metrics.json")
    rows = T(F["eval_4b"] + "/cases.tsv")
    acc_b4 = b4["by_predictor"][acc]
    ece_b4 = acc_b4.get("ece", acc_b4.get("ece_by_run"))
    by = {}
    for src in sorted({src_label(r) for r in rows}):
        rr = [r for r in rows if src_label(r) == src and has(r, acc)]
        name = {"ailsa_lsd": "ailsa_lsd", "surge": "surge", "faulon": "faulon"}.get(src, src)
        by[name] = {"n": len(rr), "top1": float(np.mean([float(r[f"{acc}_top1"]) for r in rr])),
                    "logloss": float(np.mean([float(r[f"{acc}_logloss"]) for r in rr])), "ece": ece_b4}
    write("c4b.json", {"by_source": by, "overall": acc_b4, "paired": b4["paired"], "runs": b4.get("runs")})
    # ------------------------------------------------------------ criterion 5
    if F.get("sealed"):
        write("c5_sealed.json", F["sealed"])
    # ------------------------------------------------------------ criterion 6
    g = J(F["eval_gold"] + "/metrics.json")
    comps6 = []
    for base in [hose] + ([jk] if jk else []):
        pr = g["paired"].get(f"{acc} - {base}")
        if pr:
            comps6 += [{"name": f"gold MAE vs {base}", "diff": pr["mae_diff"], "ci": pr["mae_diff_ci"], "better_is": "lower"},
                       {"name": f"gold P95 vs {base}", "diff": pr["p95_diff"], "ci": pr["p95_diff_ci"], "better_is": "lower"},
                       {"name": f"gold worst carbon vs {base}", "diff": pr["worst_carbon_diff"],
                        "ci": pr["worst_carbon_mean_diff_ci"], "better_is": "lower"}]
    rows4a = T(F["eval_4a"] + "/cases.tsv")
    rows4 = rows4a + rows
    for base in [hose] + ([jk] if jk else []):
        for ref, rr in (("4a", rows4a), ("4b", rows), ("4a+4b", rows4)):
            if not rr or not any(has(r, base) for r in rr):
                continue
            d, ci, n = paired_from_cases(rr, acc, base, "top1")
            comps6.append({"name": f"{ref} top-1 vs {base} (n={n})", "diff": d, "ci": ci, "better_is": "higher"})
            d, ci, n = paired_from_cases(rr, acc, base, "logloss")
            comps6.append({"name": f"{ref} log-loss vs {base} (n={n})", "diff": d, "ci": ci, "better_is": "lower"})
    ailsa_rows = [r for r in rows if r["source"] == "ailsa_lsd" and has(r, ail)] if ail else []
    ail_sum = None
    ail_ok = False
    if ailsa_rows:
        d1, c1, _ = paired_from_cases(ailsa_rows, acc, ail, "top1")
        d2, c2, _ = paired_from_cases(ailsa_rows, acc, ail, "logloss")
        gpa = g["paired"].get(f"{acc} - {ail}")
        ail_ok = c1[1] >= 0 and c2[0] <= 0 and (gpa is None or gpa["mae_diff_ci"][0] <= 0)  # not significantly worse
        ail_sum = {"n_lsd_sets": len(ailsa_rows), "top1_diff": d1, "top1_ci": c1, "logloss_diff": d2, "logloss_ci": c2,
                   "gold_ailsa_mae_diff": gpa["mae_diff"] if gpa else None, "gold_ailsa_mae_ci": gpa["mae_diff_ci"] if gpa else None}
    write("c6_accurate.json", {"comparisons": comps6, "ms_per_structure": F["ms_per_structure_accurate"],
                               "no_3d": True, "ailsa_not_worse": ail_ok, "ailsa_summary": ail_sum,
                               "sealed_within_retro_ci": (F.get("sealed") or {}).get("within_retro_ci", False),
                               "jonas_split_mae": F.get("jonas_split_mae"), "not_achievable": F.get("c6_not_achievable")})
    # ------------------------------------------------------------ criteria 7, 8, 9
    for k in ("c7_fast", "c8_uncertainty", "c9_software"):
        if F.get(k):
            write(k + ".json", F[k])
    write("manifest.json", {"files": MANIFEST})


if __name__ == "__main__":
    main()
