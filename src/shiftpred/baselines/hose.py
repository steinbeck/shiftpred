"""HOSE-code baseline (CDK-compatible codes via `hosegen`) built from the same training data.

Prediction for a carbon: mean of the training shifts sharing its HOSE code at the largest radius
(max_radius .. 1) with at least `min_count` entries. Documented fallback when no radius matches:
the training mean of the atom's fine carbon class (status 'fallback'). Molecules are handled
without explicit hydrogens (as in AILSA). Solvent is ignored, as in classical HOSE predictors.
"""
from __future__ import annotations

import pickle
from collections import defaultdict

import numpy as np

from ..chem import carbon_class

_GEN = None


def _gen():
    global _GEN
    if _GEN is None:
        from hosegen import HoseGenerator

        _GEN = HoseGenerator()
    return _GEN


def hose_codes(mol, idx: int, max_radius: int) -> list[str]:
    g = _gen()
    return [g.get_Hose_codes(mol, idx, max_radius=r) for r in range(1, max_radius + 1)]


def _codes_for_record(args):
    smiles, atoms, shifts, max_radius = args
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return []
    out = []
    for a, y in zip(atoms, shifts):
        try:
            codes = hose_codes(m, a, max_radius)
        except Exception:  # noqa: BLE001
            continue
        out.append((codes, y, carbon_class(m.GetAtomWithIdx(a))))
    return out


class HoseTable:
    def __init__(self, max_radius: int = 5, min_count: int = 1):
        self.max_radius = max_radius
        self.min_count = min_count
        self.tables = [defaultdict(list) for _ in range(max_radius + 1)]
        self.class_mean = {}

    def build(self, records, processes: int = 16):
        """records: iterable of (smiles, atom_indices, shifts)."""
        from multiprocessing import Pool

        args = [(s, a, y, self.max_radius) for s, a, y in records]
        cls = defaultdict(list)
        with Pool(processes) as pool:
            for res in pool.imap_unordered(_codes_for_record, args, chunksize=64):
                for codes, y, c in res:
                    for r, code in enumerate(codes, start=1):
                        self.tables[r][code].append(y)
                    cls[c].append(y)
        self.tables = [{k: (float(np.mean(v)), len(v), float(np.std(v))) for k, v in t.items()}
                       for t in self.tables]
        self.class_mean = {k: float(np.mean(v)) for k, v in cls.items()}
        return self

    def predict_atom(self, mol, idx: int, exclude_self=None):
        codes = hose_codes(mol, idx, self.max_radius)
        for r in range(self.max_radius, 0, -1):
            hit = self.tables[r].get(codes[r - 1])
            if hit and hit[1] >= self.min_count:
                return hit[0], r, hit[1], hit[2]
        return self.class_mean.get(carbon_class(mol.GetAtomWithIdx(idx)), 100.0), 0, 0, float("nan")

    def predict_mol(self, mol):
        return {a.GetIdx(): self.predict_atom(mol, a.GetIdx()) for a in mol.GetAtoms() if a.GetSymbol() == "C"}

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"max_radius": self.max_radius, "min_count": self.min_count,
                         "tables": self.tables, "class_mean": self.class_mean}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            d = pickle.load(f)
        t = cls(d["max_radius"], d["min_count"])
        t.tables, t.class_mean = d["tables"], d["class_mean"]
        return t
