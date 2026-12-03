"""Parse nmrshiftdb2withsignals.sd into per-spectrum 13C records.

Each SD record is one molecule with zero or more spectra. Spectrum fields look like
`> <Spectrum 13C 0>` with value `shift;intensity+mult;atomidx0|...`. Per-spectrum metadata
(solvent, temperature, field, assignment method, program) are encoded `k:value` where k is
the spectrum index. A spectrum with a non-empty `Program` or `NMRProgram` entry is calculated
(commercial predictors, HOSE, CSEARCH, DFT) and is never used as measured data.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterator

MULT_H = {"Q": 3, "T": 2, "D": 1, "S": 0}


@dataclass
class SDSpectrum:
    index: int
    nucleus: str
    signals: list  # (shift, mult or None, atom_idx0)
    meta: dict = field(default_factory=dict)


@dataclass
class SDRecord:
    nmrshiftdb_id: int
    title: str
    molblock: str
    inchikey: str
    spectra: list


def _parse_indexed(value: str) -> dict:
    """'0:298 1:300 ' -> {0: '298', 1: '300'}; values may contain spaces."""
    out = {}
    for m in re.finditer(r"(?:^|\s)(\d+):(.*?)(?=\s\d+:|\s*$)", value.strip()):
        out[int(m.group(1))] = m.group(2).strip()
    return out


def _parse_signals(value: str) -> list:
    sigs = []
    for part in value.strip().split("|"):
        part = part.strip()
        if not part:
            continue
        f = part.split(";")
        if len(f) < 3:
            continue
        try:
            shift = float(f[0])
            atom = int(f[2])
        except ValueError:
            continue
        m = re.search(r"([QTDS])\s*$", f[1].strip())
        sigs.append((shift, m.group(1) if m else None, atom))
    return sigs


def iter_records(path: str) -> Iterator[SDRecord]:
    with open(path, encoding="utf-8", errors="replace") as fh:
        buf = []
        for line in fh:
            if line.startswith("$$$$"):
                rec = _parse_record(buf)
                buf = []
                if rec is not None:
                    yield rec
            else:
                buf.append(line.rstrip("\n"))


def _parse_record(lines: list) -> SDRecord | None:
    try:
        end = next(i for i, l in enumerate(lines) if l.startswith("M  END"))
    except StopIteration:
        return None
    molblock = "\n".join(lines[: end + 1]) + "\n"
    props = {}
    i = end + 1
    while i < len(lines):
        m = re.match(r"^>\s*<(.+?)>", lines[i])
        if m:
            key = m.group(1)
            vals = []
            i += 1
            while i < len(lines) and lines[i].strip() != "":
                vals.append(lines[i])
                i += 1
            props[key] = " ".join(vals)
        i += 1
    try:
        nid = int(props.get("nmrshiftdb2 ID", "").strip())
    except ValueError:
        return None
    meta_keys = {
        "Solvent": "solvent", "Temperature [K]": "temperature", "Field Strength [MHz]": "field",
        "Assignment Method": "assignment_method", "Program": "program", "NMRProgram": "nmr_program",
        "NMRMethod": "nmr_method", "GeomMethod": "geom_method",
    }
    per_idx = {k2: _parse_indexed(props[k]) for k, k2 in meta_keys.items() if k in props}
    spectra = []
    for key, value in props.items():
        m = re.match(r"^Spectrum (\S+) (\d+)$", key)
        if not m:
            continue
        idx = int(m.group(2))
        meta = {k2: d.get(idx) for k2, d in per_idx.items() if d.get(idx) not in (None, "")}
        spectra.append(SDSpectrum(idx, m.group(1), _parse_signals(value), meta))
    title = lines[0].strip() if lines else ""
    return SDRecord(nid, title, molblock, props.get("INChI key", "").strip(), spectra)


def is_calculated(spec: SDSpectrum) -> bool:
    return bool(spec.meta.get("program") or spec.meta.get("nmr_program"))
