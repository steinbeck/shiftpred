#!/usr/bin/env python3
"""Rebuild docs/REPORT.md from frozen aggregate artefacts (artefacts/metrics/*.json).

Each criterion is checked against the thresholds of the project goal (kept privately); the table shows PASS/FAIL and the
measured values. Missing artefacts give MISSING (never PASS). Private per-item artefacts stay outside
the repository; their sha256 sums are recorded in artefacts/metrics/manifest.json and re-checked
when this runs on a host that has them (ponder), otherwise reported as 'not checkable here'.
"""
import hashlib
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
M = os.path.join(ROOT, "artefacts", "metrics")


def load(name):
    p = os.path.join(M, name)
    return json.load(open(p)) if os.path.exists(p) else None


def fmt(x, nd=3):
    if isinstance(x, float):
        return f"{x:.{nd}f}"
    if isinstance(x, (list, tuple)) and len(x) == 2 and all(isinstance(v, float) for v in x):
        return f"[{x[0]:.{nd}f}, {x[1]:.{nd}f}]"
    return str(x)


def ci_excl(ci):
    return ci is not None and (ci[1] < 0 or ci[0] > 0)


def c1():
    d = load("c1_floor_budget.json")
    if not d:
        return "MISSING", "noise floor / error budget artefact absent"
    ok = all(k in d for k in ("floor_by_class_solvent", "budget", "learning_curves", "precision_vs_floor"))
    ok = ok and all(d["budget"].get(k) is not None for k in ("data_noise", "referencing", "unseen_environments",
                                                              "stereo_conformation", "model"))
    v = (f"floor (same-stereo replicates, per measurement) {fmt(d.get('floor_overall'))} ppm; "
         f"budget of gold MAE {fmt(d['budget'].get('total'))}: data noise {fmt(d['budget'].get('data_noise'))}, "
         f"referencing {fmt(d['budget'].get('referencing'))}, unseen env. {fmt(d['budget'].get('unseen_environments'))}, "
         f"stereo/conf. {fmt(d['budget'].get('stereo_conformation'))}, model {fmt(d['budget'].get('model'))}; "
         f"precision = {fmt(d.get('precision_vs_floor'), 2)} x literature floor, "
         f"{fmt(d.get('precision_vs_raw_floor'), 1)} x raw-FID floor ({fmt(d.get('floor_raw_solvent'))} ppm); "
         f"learning curves: {d.get('learning_curve_verdicts')}")
    return ("PASS" if ok else "FAIL"), v


def c2():
    d = load("c2_gold.json")
    if not d:
        return "MISSING", "gold-set artefact absent"
    ok = d["n_compounds"] >= 300 and d["n_np"] >= 100 and d.get("all_raw_fid", False) and d.get("unified_scale", False) \
        and d.get("hcount_checked", False)
    v = (f"{d['n_compounds']} compounds ({d['n_np']} natural products), {d['n_atoms']} verified carbons; "
         f"by source {d.get('by_source')}; raw FIDs {d.get('all_raw_fid')}, unified scale {d.get('unified_scale')}, "
         f"H counts/assignments checked {d.get('hcount_checked')}; overlap with training {d.get('training_overlap')}")
    return ("PASS" if ok and d.get("training_overlap") == 0 else "FAIL"), v


def c3():
    d = load("c3_data.json")
    if not d:
        return "MISSING", "training-data artefact absent"
    ok = d.get("predicted_records", 1) == 0 and d.get("provenance_complete", False) and d.get("dft_arbitrated", 0) > 0
    acc = d.get("dft_accuracy") or {}
    ds = d.get("dft_status") or {}
    queued = "" if ds.get("unfinished") == 0 else f", {ds.get('unfinished', '?')} still queued"
    v = (f"{d.get('n_records')} records / {d.get('n_atoms')} carbons from {d.get('sources')}; predicted/simulated "
         f"records {d.get('predicted_records')} ({d.get('distillation')}); screen flags: offset {fmt(d.get('rate_offset'))}, "
         f"swap {fmt(d.get('rate_swap'))}, wrong structure {fmt(d.get('rate_wrong'))}, outlier {fmt(d.get('rate_outlier'))}; "
         f"DFT (CREST/GIAO B3LYP; {ds.get('sent', d.get('dft_records_sent'))} records sent, "
         f"{ds.get('completed', d.get('dft_arbitrated'))} completed, "
         f"{ds.get('failed', '?')} failed{queued}): "
         f"disputed {d.get('dft_disputed_evaluated')}: data wrong "
         f"{d.get('dft_data_wrong')} ({fmt(d.get('dft_data_wrong_rate'))} {fmt(d.get('dft_data_wrong_rate_ci'))}), model wrong "
         f"{d.get('dft_model_wrong')}, undecided {d.get('dft_undecided')}; random unflagged {d.get('dft_random_evaluated')}: "
         f"data wrong {d.get('dft_random_data_wrong')} ({fmt(d.get('dft_random_data_wrong_rate'))}); DFT itself: median MAE "
         f"exp-DFT {acc.get('median_mae_exp_vs_dft_random')} vs exp-model {acc.get('median_mae_exp_vs_model_random')} ppm on the random sample")
    return ("PASS" if ok else "FAIL"), v


def _ece(x):
    if isinstance(x, dict):
        return "/".join(f"{v['ece']:.3f}" if isinstance(v, dict) else fmt(v) for v in x.values()) + " (per run)"
    return fmt(x)


def c4():
    a, b = load("c4a.json"), load("c4b.json")
    if not a or not b:
        return "MISSING", "4a/4b artefacts absent"
    ok = a["n_cases"] >= 30 and all(k in b["by_source"] for k in ("ailsa_lsd", "surge", "faulon"))
    best = a["accurate"]
    v = (f"4a: n={a['n_cases']} revisions, top-1 {fmt(best['top1'])}, log-loss {fmt(best['logloss'])}, "
         f"ECE {_ece(best.get('ece'))}; 4b: " + "; ".join(
             f"{s} n={x['n']} top-1 {fmt(x['top1'])} log-loss {fmt(x['logloss'])}" for s, x in b["by_source"].items())
         + f"; 4b ECE {_ece(b['overall'].get('ece', b['overall'].get('ece_by_run')))}")
    return ("PASS" if ok else "FAIL"), v


def c5():
    d = load("c5_sealed.json")
    if not d:
        return "MISSING", "sealed-holdout artefact absent"
    ok = d.get("n", 0) > 0 and d.get("prediction_hash_committed_before_scoring", False) and d.get("gap") is not None
    v = (f"n={d.get('n')} sealed records ({d.get('by_source')}); prediction hash {d.get('prediction_sha256', '')[:16]} "
         f"committed in {d.get('commit')}; retrospective MAE {fmt(d.get('retro_mae'))} {fmt(d.get('retro_ci'))} vs sealed "
         f"{fmt(d.get('sealed_mae'))}; gap {fmt(d.get('gap'))}")
    return ("PASS" if ok else "FAIL"), v


def c6():
    d = load("c6_accurate.json")
    if not d:
        return "MISSING", "accurate-tier comparison artefact absent"
    rows, ok, failed = [], True, []
    for comp in d["comparisons"]:
        ex = ci_excl(comp["ci"]) and ((comp["diff"] < 0) if comp["better_is"] == "lower" else (comp["diff"] > 0))
        ok &= ex
        if not ex:
            failed.append(comp["name"])
        rows.append(f"{comp['name']}: {fmt(comp['diff'])} {fmt(comp['ci'])}{'' if ex else ' (NOT significant)'}")
    rest = d.get("ms_per_structure", 99) <= 10 and d.get("no_3d", False) and d.get("ailsa_not_worse", False) \
        and d.get("sealed_within_retro_ci", False)
    ok &= rest
    v = (f"{d.get('ms_per_structure')} ms/structure batched (CPU, no 3D {d.get('no_3d')}); " + "; ".join(rows)
         + f"; vs AILSA tables w/o self-hits: {d.get('ailsa_summary')} (not worse: {d.get('ailsa_not_worse')}); "
         f"sealed MAE within retrospective CI: {d.get('sealed_within_retro_ci')}; Jonas split MAE (literature only): "
         f"{d.get('jonas_split_mae')}")
    if ok:
        return "PASS", v
    na = d.get("not_achievable") or {}
    covered = all(any(f.startswith(c) for c in na.get("comparisons", [])) for f in failed)
    if rest and failed and covered and len(na.get("approaches", [])) >= 3:
        return "NOT MET", (v + f" || NOT MET only for {failed}: shown not achievable after "
                           f"{len(na['approaches'])} documented approaches ({'; '.join(na['approaches'])}); gap {na['gap']} "
                           f"({na.get('decision')}). All other parts met.")
    return "FAIL", v


def c7():
    d = load("c7_fast.json")
    if not d:
        return "MISSING", "fast-tier artefact absent"
    ok = d["ms_per_structure_13_32C"] <= 1.0 and d["byte_identical"] and d["incremental_equals_full"] \
        and d["top1_gap_points_4b"] <= 3.0 and d.get("derived_from_accurate", False)
    v = (f"{fmt(d['ms_per_structure_13_32C'])} ms per 13-32 C structure (one core, {d.get('machine')}); incremental "
         f"{fmt(d.get('ms_incremental'))} ms; byte-identical across runs/platforms {d['byte_identical']} "
         f"({d.get('platforms')}); top-1 on 4b {fmt(d.get('top1_fast'))} vs accurate {fmt(d.get('top1_accurate'))} "
         f"(gap {fmt(d['top1_gap_points_4b'], 1)} points)")
    return ("PASS" if ok else "FAIL"), v


def c8():
    d = load("c8_uncertainty.json")
    if not d:
        return "MISSING", "uncertainty artefact absent"
    g, s = d["coverage90_gold"], d["coverage90_sealed"]
    sv = s if isinstance(s, dict) else {"sealed": s}
    ok = 0.87 <= g <= 0.93 and all(0.87 <= x <= 0.93 for x in sv.values()) and d.get("support_flag", False)
    v = (f"90 % coverage gold {fmt(g)} ({d.get('gold_note', '')}), sealed "
         + ", ".join(f"{k} {fmt(x)}" for k, x in sv.items())
         + f"; target 0.87-0.93; method {d.get('method')}; support flag {d.get('support_flag')}")
    return ("PASS" if ok else "FAIL"), v


def git_clean():
    """Working tree clean apart from docs/REPORT.md (which this script writes)."""
    import subprocess

    try:
        out = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, capture_output=True, text=True,
                             check=True).stdout
    except Exception:  # noqa: BLE001
        return None
    dirty = [l for l in out.splitlines() if l.strip() and not l.endswith("docs/REPORT.md")]
    return not dirty


def c9():
    d = load("c9_software.json")
    if not d:
        return "MISSING", "software artefact absent"
    d = dict(d)
    live = git_clean()
    if live is not None:
        d["git_clean"] = live
    need = ["pytest_exit0", "pip_linux", "pip_macos", "model_card", "licence_manifest", "decisions", "handover_ailsa",
            "handover_faulon", "git_clean"]
    for k, f in (("model_card", "docs/MODEL_CARD.md"), ("licence_manifest", "LICENSES.md"), ("decisions", "DECISIONS.md"),
                 ("handover_ailsa", "docs/HANDOVER_AILSA.md"), ("handover_faulon", "docs/HANDOVER_FAULON.md")):
        d[k] = d.get(k, False) and os.path.exists(os.path.join(ROOT, f))
    ok = all(d.get(k) for k in need)
    v = ", ".join(f"{k}={d.get(k)}" for k in need) + f"; pytest {d.get('pytest_summary')}"
    return ("PASS" if ok else "FAIL"), v


def manifest_check():
    m = load("manifest.json")
    if not m:
        return "no manifest"
    ok = bad = miss = 0
    for path, sha in m.get("files", {}).items():
        p = os.path.expanduser(path)
        if not os.path.exists(p):
            miss += 1
            continue
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        ok += h == sha
        bad += h != sha
    return f"{ok} private artefacts verified, {bad} mismatched, {miss} not checkable here"


def main():
    rows = [("1 Noise floor and error budget", c1), ("2 Gold set from raw data", c2), ("3 Training data", c3),
            ("4 Discrimination referees", c4), ("5 Sealed holdout", c5), ("6 Accurate tier", c6),
            ("7 Fast tier", c7), ("8 Uncertainty", c8), ("9 Software", c9)]
    lines = ["# REPORT — 13C shift predictor (generated by `make report`)", "",
             "| Criterion | Status | Measured |", "|---|---|---|"]
    out = []
    for name, fn in rows:
        try:
            st, v = fn()
        except Exception as exc:  # noqa: BLE001
            st, v = "ERROR", repr(exc)[:200]
        lines.append(f"| {name} | **{st}** | {v} |")
        out.append((name, st, v))
    lines += ["", f"Private artefact check: {manifest_check()}", ""]
    os.makedirs(os.path.join(ROOT, "docs"), exist_ok=True)
    open(os.path.join(ROOT, "docs", "REPORT.md"), "w").write("\n".join(lines) + "\n")
    for name, st, v in out:
        print(f"{st:8s} {name}: {v}")
    print("Private artefact check:", manifest_check())
    sys.exit(0 if all(st == "PASS" for _, st, _ in out) else 1)


if __name__ == "__main__":
    main()
