"""One NMR sample folder: find its experiments, derive referenced 13C peak lists, DEPT signs.

Used by the gold-set builders. Inputs are raw Bruker experiment folders; outputs are peak lists
on two scales:
  unified  — IUPAC unified scale (Xi transfer from the 1H residual solvent line)
  solvent  — 13C solvent line set to its tabulated value (the convention of most literature)
"""
from __future__ import annotations

import glob
import os
from dataclasses import dataclass, field

import numpy as np

from .process import (SOLVENTS, Spectrum1D, canonical_solvent, pick_peaks, process_1d,
                      read_jcamp_params, solvent_multiplet_center, XI_DSS, XI_TMS)


def classify_experiment(expdir: str) -> str | None:
    a = read_jcamp_params(os.path.join(expdir, "acqus"))
    if not a:
        return None
    pp = a.get("PULPROG", "").strip("<>").lower()
    nuc = a.get("NUC1", "").strip("<>")
    is2d = os.path.exists(os.path.join(expdir, "acqu2s"))
    if not is2d:
        if nuc == "1H" and not any(k in pp for k in ("noesy", "selno", "roesy", "1d", "lc1")):
            return "1H"
        if nuc == "13C":
            if "deptq" in pp:
                return "DEPTQ"
            if "dept" in pp:
                return "DEPT135" if "135" in pp or "sp135" in pp else ("DEPT90" if "90" in pp else "DEPT")
            if "jmod" in pp or "apt" in pp:
                return "APT"
            if pp.startswith("zg") or "pg" in pp or "dc" in pp:
                return "13C"
        return None
    if "hsqc" in pp or "hmqc" in pp:
        return "HSQCED" if "ed" in pp else "HSQC"
    if "hmbc" in pp:
        return "HMBC"
    if "cosy" in pp:
        return "COSY"
    return None


@dataclass
class SampleExperiments:
    folder: str
    by_type: dict = field(default_factory=dict)  # type -> list of expdirs (sorted by expno)

    def first(self, t):
        v = self.by_type.get(t) or []
        return v[0] if v else None


def find_experiments(folder: str) -> SampleExperiments:
    se = SampleExperiments(folder)
    dirs = [d for d in glob.glob(os.path.join(folder, "*")) if os.path.isdir(d)]

    def key(d):
        b = os.path.basename(d)
        return (0, int(b)) if b.isdigit() else (1, b)

    for d in sorted(dirs, key=key):
        if not (os.path.exists(os.path.join(d, "fid")) or os.path.exists(os.path.join(d, "ser"))):
            continue
        t = classify_experiment(d)
        if t:
            se.by_type.setdefault(t, []).append(d)
    return se


@dataclass
class Referenced13C:
    expdir: str
    solvent: str | None
    nu_unified: float | None  # Hz, 13C reference frequency on the unified scale
    nu_solvent: float | None  # Hz, 13C reference frequency from the 13C solvent line
    peaks_hz: list  # (freq Hz, height)
    noise: float
    notes: list = field(default_factory=list)

    def ppm(self, scale: str) -> list[float]:
        nu = self.nu_unified if scale == "unified" else self.nu_solvent
        if nu is None:
            return []
        return [(f - nu) / nu * 1e6 for f, _ in self.peaks_hz]

    @property
    def offset_unified_minus_solvent(self) -> float | None:
        """delta(unified) - delta(solvent scale) for the same line, ppm."""
        if self.nu_unified is None or self.nu_solvent is None:
            return None
        return (self.nu_solvent - self.nu_unified) / self.nu_unified * 1e6


def _operator_zero_hz(spec: Spectrum1D) -> float:
    if spec.topspin_ppm is not None:
        return float(spec.freq_hz[int(np.argmin(np.abs(spec.topspin_ppm)))])
    return spec.bf1 * 1e6


def tms_1h_frequency(h1: Spectrum1D, solvent: str) -> float | None:
    """Absolute 1H frequency of the reference compound (TMS; DSS for D2O).

    D2O: the DSS methyl singlet near the operator's 0 ppm is used when present (BMRB samples carry
    DSS); otherwise the HDO line at 4.79 ppm (temperature dependent, less accurate)."""
    if solvent == "D2O":
        nu0 = _operator_zero_hz(h1)
        pk = [(f, h) for f, h in pick_peaks(h1, snr=20.0, min_sep_hz=0.5) if abs(f - nu0) <= 0.1 * h1.bf1]
        if pk:
            return max(pk, key=lambda t: t[1])[0]
    sd = SOLVENTS.get(solvent)
    if not sd or not sd["h"]:
        return None
    nu0 = _operator_zero_hz(h1)
    dh = sd["h"][0]
    centre = solvent_multiplet_center(h1, nu0 * (1 + dh * 1e-6), window_hz=0.12 * h1.bf1)
    if centre is None:
        return None
    return centre / (1 + dh * 1e-6)


def referenced_13c(c13_dir: str, h1_dir: str | None, snr: float = 3.0,
                   both_signs: bool = False, solvent: str | None = None) -> Referenced13C:
    """Process a 13C-type experiment and reference it on both scales.

    both_signs: pick negative lines too (APT/JMOD, DEPTQ). peaks_hz holds (freq, snr).
    solvent: overrides the acquisition parameter SOLVENT (often a stale default on some consoles).
    """
    from .process import noise_sd

    c13 = process_1d(c13_dir)
    solv = solvent or c13.solvent
    notes = [f"phase {c13.params.get('phase', '')}"]
    nu_unified = None
    if h1_dir:
        try:
            h1 = process_1d(h1_dir)
            solv = solv or h1.solvent
            nu_tms = tms_1h_frequency(h1, solv) if solv else None
            if nu_tms:
                # IUPAC unified scale: Xi(13C) = 25.145020 % of the 1H reference line for every
                # solvent (D-012). For aqueous samples the DSS methyl line is that 1H reference;
                # Xi_DSS = 25.144953 % (the biomolecular/BMRB convention) would put 13C 2.66 ppm higher.
                nu_unified = XI_TMS * nu_tms
            else:
                notes.append("1H solvent line not found")
        except Exception as exc:  # noqa: BLE001
            notes.append(f"1H processing failed: {exc}"[:120])
    nu_solvent = None
    sd = SOLVENTS.get(solv or "")
    if sd and sd["c"]:
        dc = sd["c"][0]
        nu0 = nu_unified if nu_unified else _operator_zero_hz(c13)
        probe = c13 if not both_signs else Spectrum1D(c13.nucleus, c13.solvent, c13.freq_hz,
                                                      np.abs(c13.data), c13.sfo1, c13.bf1)
        centre = solvent_multiplet_center(probe, nu0 * (1 + dc * 1e-6), window_hz=2.0 * c13.bf1)
        if centre is not None:
            nu_solvent = centre / (1 + dc * 1e-6)
        else:
            notes.append("13C solvent line not found")
    noise = noise_sd(c13.data)
    peaks = [(f, h / noise) for f, h in pick_peaks(c13, snr=snr, min_sep_hz=3.0)]
    if both_signs:
        neg = Spectrum1D(c13.nucleus, c13.solvent, c13.freq_hz, -c13.data, c13.sfo1, c13.bf1)
        peaks += [(f, h / noise) for f, h in pick_peaks(neg, snr=snr, min_sep_hz=3.0)]
        peaks.sort(key=lambda p: -p[0])
    return Referenced13C(c13_dir, solv, nu_unified, nu_solvent, peaks, noise, notes)


def dept_signs(dept_dir: str, nu_ref: float, snr: float = 5.0) -> list[tuple[float, int]]:
    """(ppm on the given 13C reference, sign) for DEPT-135 peaks (+1: CH/CH3, -1: CH2)."""
    sp = process_1d(dept_dir)
    out = []
    for sign in (1, -1):
        s2 = Spectrum1D(sp.nucleus, sp.solvent, sp.freq_hz, sign * sp.data, sp.sfo1, sp.bf1)
        for f, _ in pick_peaks(s2, snr=snr, min_sep_hz=3.0):
            out.append(((f - nu_ref) / nu_ref * 1e6, sign))
    return out


def hsqc_crosspeaks(expdir: str, snr: float = 4.0, procno: int = 1):
    """Cross peaks of a processed HSQC (pdata 2rr): list of (dC_op, dH_op, sign, snr).

    Uses the operator's processed 2D (only for H-count/assignment checks, never for shifts).
    Axes on the operator's referencing; callers allow a tolerance / estimate an offset.
    """
    import nmrglue as ng
    from scipy.ndimage import maximum_filter

    pdir = os.path.join(expdir, "pdata", str(procno))
    if not os.path.exists(os.path.join(pdir, "2rr")):
        return None
    dic, data = ng.bruker.read_pdata(pdir, scale_data=True)
    data = np.asarray(data, float)
    p2, p1 = dic["procs"], dic["proc2s"]

    def axis(p, n):
        return float(p["OFFSET"]) - np.arange(n) * (float(p["SW_p"]) / float(p["SF"])) / n

    ax_c = axis(p1, data.shape[0])
    ax_h = axis(p2, data.shape[1])
    a = np.abs(data)
    med = np.median(a)
    sd = 1.4826 * np.median(np.abs(a - med)) or 1.0
    thr = med + snr * sd
    loc = (a == maximum_filter(a, size=(3, 3))) & (a > thr)
    ii, jj = np.nonzero(loc)
    out = [(float(ax_c[i]), float(ax_h[j]), int(np.sign(data[i, j])), float((a[i, j] - med) / sd))
           for i, j in zip(ii, jj)]
    hsqc_crosspeaks.last_f1_res = float(abs(ax_c[1] - ax_c[0])) if len(ax_c) > 1 else 0.0
    return out


def protonated_check(c_shift: float, n_h: int, peaks, edited: bool, tol_c: float = 0.35,
                     ch2_sign: int | None = None) -> str:
    """Compare a carbon's H count with HSQC cross peaks near its 13C shift.

    Returns 'ok', 'fail' or 'unclear'. For edited HSQC the CH2 sign must be known
    (ch2_sign, estimated per spectrum by the caller from carbons of known multiplicity).
    """
    near = [p for p in peaks if abs(p[0] - c_shift) <= tol_c]
    if n_h == 0:
        return "ok" if not near else "unclear"  # overlap with a protonated carbon is possible
    if not near:
        return "fail"
    if not edited or ch2_sign is None:
        return "ok"
    signs = {p[2] for p in near}
    want = ch2_sign if n_h == 2 else -ch2_sign
    return "ok" if want in signs else ("unclear" if len(signs) > 1 else "fail")
