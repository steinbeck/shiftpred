"""Re-derive 13C shifts from raw Bruker FIDs and reference them to the IUPAC unified scale.

Pipeline for one sample folder:
1. 1H spectrum of the same sample -> absolute frequency of the residual solvent (or TMS) line
   -> absolute 1H frequency of TMS (or DSS for D2O) on that magnet/lock setting.
2. 13C reference frequency = Xi * nu(1H, TMS)  (IUPAC 2008: Xi = 25.145020 % for TMS,
   25.144953 % for DSS in aqueous solution).
3. 13C FID -> spectrum (digital filter removed, EM, zero fill, FT, phase, baseline) -> peaks on
   the absolute frequency axis -> delta = (nu - nu_ref) / nu_ref * 1e6.
As an independent check the 13C solvent line is located and compared with its IUPAC/Fulmer
value; the difference is reported per sample (referencing component of the error budget).

Only nmrglue + numpy. Nothing here reads a structure or a literature list.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np

XI_TMS = 25.145020e-2
XI_DSS = 25.144953e-2

# Residual 1H solvent lines and 13C solvent lines relative to TMS (Fulmer et al.,
# Organometallics 2010, 29, 2176). For D2O the 13C scale is DSS-based (no 13C solvent line).
SOLVENTS = {
    "CDCl3": {"h": [7.26], "c": [77.16], "aliases": ["CDCL3", "CHLOROFORM"]},
    "CD3OD": {"h": [3.31], "c": [49.00], "aliases": ["MEOD", "CD3OD", "METHANOL", "MEOD4"]},
    "DMSO": {"h": [2.50], "c": [39.52], "aliases": ["DMSO", "DMSO-D6", "DMSOD6"]},
    "C6D6": {"h": [7.16], "c": [128.06], "aliases": ["C6D6", "BENZENE"]},
    "Acetone": {"h": [2.05], "c": [29.84, 206.26], "aliases": ["ACETONE", "ACETONE-D6", "ACET"]},
    "CD3CN": {"h": [1.94], "c": [1.32, 118.26], "aliases": ["CD3CN", "ACETONITRILE", "ACN"]},
    "CD2Cl2": {"h": [5.32], "c": [53.84], "aliases": ["CD2CL2", "DCM", "METHYLENECHLORIDE"]},
    "Pyr": {"h": [8.74, 7.58, 7.22], "c": [150.35, 135.91, 123.87], "aliases": ["PYR", "PYRIDINE", "C5D5N"]},
    "D2O": {"h": [4.79], "c": [], "aliases": ["D2O", "H2O+D2O", "H2O"]},
    "THF": {"h": [3.58, 1.72], "c": [67.21, 25.31], "aliases": ["THF", "THF-D8"]},
    "Tol": {"h": [2.08], "c": [20.43], "aliases": ["TOL", "TOLUENE"]},
    "DMF": {"h": [8.03, 2.92, 2.75], "c": [163.15, 34.89, 29.76], "aliases": ["DMF"]},
}


def canonical_solvent(name: str) -> str | None:
    if not name:
        return None
    n = re.sub(r"[^A-Z0-9+\-]", "", name.upper())
    for key, d in SOLVENTS.items():
        if n == key.upper() or n in d["aliases"]:
            return key
    for key, d in SOLVENTS.items():
        if any(n.startswith(a) for a in d["aliases"]):
            return key
    return None


def read_jcamp_params(path: str) -> dict:
    out = {}
    if not os.path.exists(path):
        return out
    txt = open(path, errors="replace").read()
    for m in re.finditer(r"^##\$?([A-Za-z0-9_]+)=\s*(.*?)\s*$", txt, re.M):
        out[m.group(1)] = m.group(2)
    return out


@dataclass
class Spectrum1D:
    nucleus: str
    solvent: str | None
    freq_hz: np.ndarray  # absolute frequency of each point (Hz)
    data: np.ndarray  # real spectrum after phasing/baseline
    sfo1: float  # MHz
    bf1: float
    params: dict = field(default_factory=dict)
    topspin_ppm: np.ndarray | None = None  # operator's ppm axis (for comparison only)

    def ppm(self, nu_ref_hz: float) -> np.ndarray:
        return (self.freq_hz - nu_ref_hz) / nu_ref_hz * 1e6


def process_1d(expdir: str, lb: float | None = None, zf: int = 4, phase: str = "topspin") -> Spectrum1D:
    """Process a Bruker 1D FID. phase='topspin' uses the operator's PHC0/PHC1, 'auto' uses ACME."""
    import nmrglue as ng

    dic, fid = ng.bruker.read(expdir)
    acq = dic["acqus"]
    procs = read_jcamp_params(os.path.join(expdir, "pdata", "1", "procs"))
    nuc = acq.get("NUC1", "").strip("<>")
    if lb is None:
        lb = 1.0 if "13C" in nuc else 0.3
    try:
        data = ng.bruker.remove_digital_filter(dic, fid)
    except ValueError:
        # DSPFVS outside nmrglue's table (old consoles): use GRPDLY if given, else no digital filter
        grp = float(acq.get("GRPDLY", -1) or -1)
        if grp > 0:
            data = ng.bruker.rm_dig_filter(fid, int(float(acq.get("DECIM", 1))), 20, grp)
        else:
            data = fid
    sw_h = float(acq["SW_h"])
    n = data.shape[-1]
    data = ng.proc_base.em(data, lb / sw_h)
    fid_em = data
    size = 1
    while size < n * zf:
        size *= 2
    data = ng.proc_base.zf_size(data, size)
    data = ng.proc_base.fft(data)
    data = ng.proc_base.rev(data)  # Bruker: reverse after FT so index 0 = highest frequency
    # Convention verified against TopSpin 1r (a 13C dataset in CD3OD, r = 0.998): after reversal apply the
    # operator's phases with inverted sign.
    phase_how = "auto"
    if phase == "topspin" and "PHC0" in procs:
        p0, p1 = -float(procs["PHC0"]), -float(procs.get("PHC1", 0))
        phase_how = "operator"
        # Older consoles/TopSpin versions (e.g. BMRB metabolomics data, DSPFVS 10 with PKNL) use a
        # different phase convention: if the operator's processed spectrum (pdata/1/1r) exists and our
        # spectrum with the operator's phases does not reproduce it, fit p0/p1 to the 1r instead.
        fit = _phase_from_1r(expdir, fid_em, sw_h, p0, p1)
        if fit is not None:
            p0, p1, phase_how = fit
        data = ng.proc_base.ps(data, p0=p0, p1=p1)
    else:
        data = ng.proc_autophase.autops(data, "acme", disp=False)
    data = ng.proc_base.di(data)
    data = baseline_poly(data)
    data = baseline_median(np.asarray(data, float), width_pts=max(31, int(150.0 / (sw_h / size))))
    sfo1 = float(acq["SFO1"])  # MHz
    bf1 = float(acq["BF1"])
    # point k (0 = highest frequency). nmrglue's fft applies fftshift, so after reversal the
    # carrier sits at index size/2 - 1: nu_k = SFO1 + SW/2 - (k + 1) * SW/size (matches TopSpin).
    k = np.arange(size)
    freq = sfo1 * 1e6 + sw_h / 2.0 - (k + 1) * sw_h / size
    solvent = canonical_solvent(acq.get("SOLVENT", "").strip("<>"))
    tppm = None
    if "SF" in procs:
        sf = float(procs["SF"]) * 1e6
        tppm = (freq - sf) / sf * 1e6
    return Spectrum1D(nuc, solvent, freq, np.asarray(data, dtype=float), sfo1, bf1,
                      {"acqus": {k2: acq[k2] for k2 in ("NS", "TE", "PULPROG", "SOLVENT") if k2 in acq},
                       "procs_SR": procs.get("SR"), "phase": phase_how}, tppm)


def _phase_from_1r(expdir: str, fid_em, sw_h: float, p0: float, p1: float, accept: float = 0.98):
    """Phase (p0, p1, how) fitted to the operator's TopSpin spectrum, or None to keep (p0, p1).

    Both spectra are smoothed (6 Hz Gaussian) so that sub-point grid differences do not matter; the
    operator convention is kept when its correlation with 1r is >= accept (all data verified so far)."""
    import nmrglue as ng
    from scipy.ndimage import gaussian_filter1d

    pd = os.path.join(expdir, "pdata", "1")
    if not os.path.exists(os.path.join(pd, "1r")):
        return None
    try:
        _, r1 = ng.bruker.read_pdata(pd, scale_data=True, all_components=False)
        r1 = np.asarray(r1, float)
    except Exception:  # noqa: BLE001
        return None
    if r1.ndim != 1 or r1.size < 1024:
        return None
    si = r1.size
    x = fid_em[:si] if fid_em.shape[-1] > si else ng.proc_base.zf_size(fid_em, si)
    x = ng.proc_base.rev(ng.proc_base.fft(x))
    sig = max(1.0, 6.0 / (sw_h / si))
    xs = gaussian_filter1d(x.real, sig) + 1j * gaussian_filter1d(x.imag, sig)
    mr = gaussian_filter1d(np.abs(r1 - np.median(r1)), sig)
    mx = np.abs(xs)
    cc = np.fft.irfft(np.fft.rfft(mx - mx.mean()) * np.conj(np.fft.rfft(mr - mr.mean())), n=si)
    sh = int(np.argmax(cc))
    sh = sh if sh < si // 2 else sh - si
    if abs(sh) > 8:
        return None  # grids do not correspond; do not trust the comparison
    rc = gaussian_filter1d(np.roll(r1, sh) - np.median(r1), sig)
    ramp = np.arange(si) / si

    def corr(a0, a1):
        y = xs * np.exp(1j * np.pi / 180 * (a0 + a1 * ramp))
        return float(np.corrcoef(y.real, rc)[0, 1])

    c_op = corr(p0, p1)
    if c_op >= accept:
        return None

    def best_p0(a1):
        y = xs * np.exp(1j * np.pi / 180 * a1 * ramp)
        th = -np.angle(np.sum(y * rc))
        return float(np.degrees(th)), float(np.corrcoef((y * np.exp(1j * th)).real, rc)[0, 1])

    grid = [(best_p0(a1), a1) for a1 in np.arange(-720.0, 720.1, 8.0)]
    (b0, bc), b1 = max(grid, key=lambda t: t[0][1])
    for a1 in np.arange(b1 - 8.0, b1 + 8.1, 0.5):
        (q0, qc) = best_p0(a1)
        if qc > bc:
            b0, bc, b1 = q0, qc, a1
    if bc <= c_op + 0.02:
        return None
    return b0, b1, f"fit-1r r={bc:.3f} (operator r={c_op:.3f})"


def baseline_poly(data: np.ndarray, order: int = 3, frac: float = 0.5) -> np.ndarray:
    """Iterative polynomial baseline on points judged to be noise (simple, robust)."""
    x = np.linspace(-1, 1, data.size)
    mask = np.ones(data.size, bool)
    for _ in range(6):
        coef = np.polynomial.polynomial.polyfit(x[mask], data[mask], order)
        base = np.polynomial.polynomial.polyval(x, coef)
        resid = data - base
        sd = 1.4826 * np.median(np.abs(resid[mask] - np.median(resid[mask])))
        mask = np.abs(resid) < 3 * sd
        if mask.mean() < frac:
            break
    return data - base


def baseline_median(data: np.ndarray, width_pts: int) -> np.ndarray:
    """Subtract a wide running median (~150 Hz): removes rolling baselines that a global
    polynomial leaves behind and that inflate the noise estimate of dilute samples."""
    from scipy.ndimage import median_filter

    w = width_pts | 1
    base = median_filter(data, size=w, mode="nearest")
    return data - base


def noise_sd(data: np.ndarray) -> float:
    """Robust noise level: MAD of the (baseline-corrected) spectrum with iterative clipping.

    Adjacent points are correlated after zero filling and apodisation, so point-to-point
    differences underestimate the noise; the spread of the signal-free baseline does not.
    """
    y = np.asarray(data, float)
    mask = np.ones(y.size, bool)
    sd = 0.0
    for _ in range(5):
        med = np.median(y[mask])
        sd = 1.4826 * np.median(np.abs(y[mask] - med))
        new = np.abs(y - med) < 4 * sd
        if new.sum() == mask.sum():
            break
        mask = new
    return float(sd)


def pick_peaks(spec: Spectrum1D, snr: float = 6.0, min_sep_hz: float = 2.0,
               prominence_snr: float | None = None) -> list[tuple[float, float]]:
    """Peaks with height and prominence above multiples of the noise; parabolic interpolation.

    Returns (absolute frequency Hz, height) sorted from high to low frequency. Prominence (not
    just height) suppresses truncation wiggles and noise spikes riding on strong lines.
    """
    from scipy.signal import find_peaks

    y = spec.data
    sd = noise_sd(y)
    df = spec.freq_hz[0] - spec.freq_hz[1]
    dist = max(1, int(round(min_sep_hz / df)))
    prom = (prominence_snr if prominence_snr is not None else snr) * sd
    idx, _ = find_peaks(y, height=snr * sd, prominence=prom, distance=dist)
    peaks = []
    for i in idx:
        if i == 0 or i == y.size - 1:
            continue
        a, b, c = y[i - 1], y[i], y[i + 1]
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if den != 0 else 0.0
        peaks.append((float(spec.freq_hz[i] - off * df), float(b)))
    return peaks


def find_line(peaks: list, guess_hz: float, window_hz: float) -> tuple[float, float] | None:
    """Strongest peak within +/- window of a guess."""
    cand = [(f, h) for f, h in peaks if abs(f - guess_hz) <= window_hz]
    return max(cand, key=lambda p: p[1]) if cand else None


def solvent_multiplet_center(spec: Spectrum1D, guess_hz: float, window_hz: float) -> float | None:
    """Centre of a deuterium-split solvent multiplet: intensity-weighted mean of the peaks in window."""
    pk = [(f, h) for f, h in pick_peaks(spec, snr=8.0, min_sep_hz=0.5) if abs(f - guess_hz) <= window_hz]
    if not pk:
        return None
    hmax = max(h for _, h in pk)
    pk = [(f, h) for f, h in pk if h > 0.15 * hmax]
    w = sum(h for _, h in pk)
    return sum(f * h for f, h in pk) / w


@dataclass
class Reference:
    nu_tms_1h: float | None  # Hz
    nu_ref_13c: float  # Hz
    method: str  # 'xi-1H-solvent', 'xi-1H-TMS', '13C-solvent', 'topspin'
    check_13c_solvent_ppm: float | None = None  # observed solvent line on our scale
    check_13c_solvent_expected: float | None = None
    notes: str = ""


def reference_13c(c13: Spectrum1D, h1: Spectrum1D | None) -> Reference:
    """Unified-scale reference for a 13C spectrum, preferring Xi transfer from the 1H solvent line."""
    solv = c13.solvent or (h1.solvent if h1 else None)
    sd = SOLVENTS.get(solv or "", None)
    xi = XI_DSS if solv == "D2O" else XI_TMS
    ref = None
    if h1 is not None and sd and sd["h"]:
        # initial guess for TMS(1H) from the operator's referencing (SF), refined on the solvent line
        if h1.topspin_ppm is not None:
            # absolute freq where operator put 0 ppm
            i0 = int(np.argmin(np.abs(h1.topspin_ppm)))
            nu0_guess = h1.freq_hz[i0]
        else:
            nu0_guess = h1.bf1 * 1e6
        dh = sd["h"][0]
        guess = nu0_guess * (1 + dh * 1e-6)
        centre = solvent_multiplet_center(h1, guess, window_hz=0.15 * h1.bf1)  # 0.15 ppm
        if centre is not None:
            nu_tms = centre / (1 + dh * 1e-6)
            ref = Reference(nu_tms, xi * nu_tms, "xi-1H-solvent")
    if ref is None and sd and sd["c"] and c13.topspin_ppm is not None:
        i0 = int(np.argmin(np.abs(c13.topspin_ppm)))
        nu0 = c13.freq_hz[i0]
        dc = sd["c"][0]
        centre = solvent_multiplet_center(c13, nu0 * (1 + dc * 1e-6), window_hz=1.0 * c13.bf1)
        if centre is not None:
            nu_ref = centre / (1 + dc * 1e-6)
            ref = Reference(None, nu_ref, "13C-solvent")
    if ref is None:
        if c13.topspin_ppm is None:
            raise ValueError("no way to reference spectrum")
        i0 = int(np.argmin(np.abs(c13.topspin_ppm)))
        ref = Reference(None, float(c13.freq_hz[i0]), "topspin", notes="operator referencing used")
    # independent check on the 13C solvent line
    if sd and sd["c"]:
        dc = sd["c"][0]
        centre = solvent_multiplet_center(c13, ref.nu_ref_13c * (1 + dc * 1e-6), window_hz=1.0 * c13.bf1)
        if centre is not None:
            ref.check_13c_solvent_ppm = (centre - ref.nu_ref_13c) / ref.nu_ref_13c * 1e6
            ref.check_13c_solvent_expected = dc
    return ref


def read_topspin_1r(expdir: str, procno: int = 1):
    """Operator-processed real spectrum and its ppm axis (for validation only)."""
    import nmrglue as ng

    pdir = os.path.join(expdir, "pdata", str(procno))
    dic, data = ng.bruker.read_pdata(pdir, scale_data=True)
    procs = dic["procs"]
    si = data.shape[-1]
    sw_p = float(procs["SW_p"])
    off = float(procs["OFFSET"])
    sf = float(procs["SF"])
    ppm = off - np.arange(si) * (sw_p / sf) / si
    return ppm, np.asarray(data, float), sf
