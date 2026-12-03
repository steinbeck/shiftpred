"""Today's AILSA HOSE tables (lucy-ng-derep.db, built from COCONUT CNMR_SHIFTS) as a predictor,
with self-hits removed exactly.

The DB stores per HOSE code and radius the running mean, count and M2 (Welford). For a test case
with true constitution k (InChIKey first block), every COCONUT compound with that first block is
looked up, its carbons' HOSE codes (hosegen, molecules without explicit H, radius 1..6 — AILSA's
convention) and shifts are computed, and their contributions are subtracted from the statistics
before lookup. Prediction: largest radius (6..1) whose code still has count > 0.
INTERNAL COMPARISON ONLY: the underlying values are predictions of a commercial program.
"""
from __future__ import annotations

import sqlite3
from collections import defaultdict

from .hose import hose_codes


class AilsaTables:
    def __init__(self, db_path: str, max_radius: int = 6, index_path: str | None = None):
        import os

        self.db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        ip = index_path or os.path.join(os.path.dirname(db_path), "ik1_index.sqlite")
        self.idx = sqlite3.connect(f"file:{ip}?mode=ro", uri=True)
        self.max_radius = max_radius
        self.loo = {}
        self._cache = {}

    def _stats(self, code: str, radius: int):
        key = (code, radius)
        if key not in self._cache:
            row = self.db.execute("select mean, count from hose_stats where hose_code=? and radius=?",
                                  (code, radius)).fetchone()
            self._cache[key] = row
        return self._cache[key]

    def set_exclusion(self, ik1: str | None):
        """Remove all COCONUT compounds with this InChIKey first block from the statistics.

        The DB's atom indices refer to the original COCONUT SD atom order, not to the stored
        SMILES, so each stored shift is attached to a carbon of the SMILES by optimal assignment
        within equal H-count classes against the table mean at the largest radius (which
        contains the compound's own value; exact when the code is unique to the compound).
        """
        import numpy as np
        from rdkit import Chem
        from scipy.optimize import linear_sum_assignment

        self.loo = defaultdict(list)
        if not ik1:
            return 0
        rows = self.idx.execute("select compound_id, smiles from idx where ik1=?", (ik1,)).fetchall()
        for cid, smi in rows:
            m = Chem.MolFromSmiles(smi)
            if m is None:
                continue
            shifts = self.db.execute("select shift_ppm, hydrogen_count from shifts where compound_id=?", (cid,)).fetchall()
            carbons = [a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "C"]
            codes = {i: hose_codes(m, i, self.max_radius) for i in carbons}
            top = {}
            for i in carbons:
                for r in range(self.max_radius, 0, -1):
                    st = self._stats(codes[i][r - 1], r)
                    if st:
                        top[i] = st[0]
                        break
            by_h = defaultdict(list)
            for y, h in shifts:
                if y is not None:
                    by_h[h].append(y)
            for h, ys in by_h.items():
                cs = [i for i in carbons if m.GetAtomWithIdx(i).GetTotalNumHs() == h and i in top]
                if not cs:
                    continue
                cost = np.abs(np.array(ys)[:, None] - np.array([top[i] for i in cs])[None, :])
                rr, cc = linear_sum_assignment(cost)
                for a, b in zip(rr, cc):
                    for r, code in enumerate(codes[cs[b]], start=1):
                        self.loo[(code, r)].append(ys[a])
        return len(rows)

    def predict_atom(self, mol, idx: int):
        codes = hose_codes(mol, idx, self.max_radius)
        for r in range(self.max_radius, 0, -1):
            st = self._stats(codes[r - 1], r)
            if not st:
                continue
            mean, count = st
            sub = self.loo.get((codes[r - 1], r))
            if sub:
                n2 = count - len(sub)
                if n2 <= 0:
                    continue
                mean = (mean * count - sum(sub)) / n2
            return float(mean), r, count, float("nan")
        return 100.0, 0, 0, float("nan")
