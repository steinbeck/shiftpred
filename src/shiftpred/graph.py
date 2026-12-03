"""Consumer-facing molecular graph: heavy atoms with explicit H counts and caller's numbering.

The contract (docs/RESEARCH-2026-11-04.md, section 3):
- input is a heavy-atom graph with explicit H counts and the caller's atom ids;
- output is keyed by those ids; H counts are never inferred from valence;
- Kekulé and aromatic input give identical predictions; renumbering only permutes the output;
- implausible graphs never make a call fail: each carbon gets a status.

`HeavyGraph` is the neutral exchange object. `to_rdkit()` builds an RDKit molecule with
`NoImplicit` set on every atom, so RDKit cannot add or remove hydrogens.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Hashable, Sequence

BOND_ORDERS = {1: 1, 2: 2, 3: 3, 4: 4}  # 4 = aromatic (input convenience)


@dataclass
class HeavyGraph:
    elements: list[str]
    hcounts: list[int]
    bonds: list[tuple[int, int, int]]  # (i, j, order) with 0-based positions; order 1,2,3 or 4=aromatic
    charges: list[int] = field(default_factory=list)
    ids: list[Hashable] = field(default_factory=list)  # caller's ids, default = positions
    # optional stereo: tetrahedral parity per atom (+1/-1 relative to neighbour id order, 0 none)
    parity: list[int] = field(default_factory=list)
    # optional double-bond stereo: {(i, j): (a, b, 'cis'|'trans')} with a~i, b~j reference neighbours
    db_stereo: dict = field(default_factory=dict)

    def __post_init__(self):
        n = len(self.elements)
        if len(self.hcounts) != n:
            raise ValueError("hcounts must have one entry per heavy atom")
        if not self.charges:
            self.charges = [0] * n
        if not self.ids:
            self.ids = list(range(n))
        if not self.parity:
            self.parity = [0] * n
        if len(set(self.ids)) != n:
            raise ValueError("atom ids must be unique")

    @property
    def n(self) -> int:
        return len(self.elements)

    def neighbours(self) -> list[list[int]]:
        nb = [[] for _ in range(self.n)]
        for i, j, _ in self.bonds:
            nb[i].append(j)
            nb[j].append(i)
        return nb

    def renumbered(self, perm):
        """New graph whose position k holds old atom perm[k]; parities are converted so that the
        stereo meaning is unchanged (parity is relative to ascending neighbour positions)."""
        inv = {old: new for new, old in enumerate(perm)}
        nb_old = self.neighbours()
        par = []
        for new, old in enumerate(perm):
            p = self.parity[old]
            if p:
                ref_old = sorted(nb_old[old])
                mapped = [inv[x] for x in ref_old]  # neighbour order that the old parity refers to
                order = sorted(range(len(mapped)), key=lambda t: mapped[t])
                inv_count = sum(1 for a in range(len(order)) for b in range(a + 1, len(order)) if order[a] > order[b])
                p = p if inv_count % 2 == 0 else -p
            par.append(p)
        dbs = {(inv[i], inv[j]): (inv[a], inv[b], k) for (i, j), (a, b, k) in self.db_stereo.items()}
        return HeavyGraph([self.elements[i] for i in perm], [self.hcounts[i] for i in perm],
                          [(inv[i], inv[j], o) for i, j, o in self.bonds], [self.charges[i] for i in perm],
                          [self.ids[i] for i in perm], par, dbs)

    # ------------------------------------------------------------------ RDKit bridge
    def to_rdkit(self, sanitize: bool = True):
        """Return (mol, status) where status is 'ok' or a short failure reason.

        On sanitisation failure an unsanitised molecule is returned with ring info and
        a best-effort aromaticity; callers flag affected carbons as 'valence violation'.
        """
        from rdkit import Chem

        rw = Chem.RWMol()
        for el, h, q in zip(self.elements, self.hcounts, self.charges):
            a = Chem.Atom(el)
            a.SetNumExplicitHs(int(h))
            a.SetNoImplicit(True)
            a.SetFormalCharge(int(q))
            rw.AddAtom(a)
        bt = {1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE,
              4: Chem.BondType.AROMATIC}
        for i, j, o in self.bonds:
            rw.AddBond(int(i), int(j), bt[int(o)])
            if o == 4:
                rw.GetAtomWithIdx(int(i)).SetIsAromatic(True)
                rw.GetAtomWithIdx(int(j)).SetIsAromatic(True)
                rw.GetBondBetweenAtoms(int(i), int(j)).SetIsAromatic(True)
        mol = rw.GetMol()
        status = "ok"
        if sanitize:
            try:
                Chem.SanitizeMol(mol)
            except Exception as exc:  # noqa: BLE001 - any RDKit failure becomes a status
                status = "valence violation: " + str(exc).split("\n")[0][:80]
                mol = rw.GetMol()
                mol.UpdatePropertyCache(strict=False)
                Chem.FastFindRings(mol)
        self._apply_stereo(mol)
        return mol, status

    def _apply_stereo(self, mol):
        from rdkit import Chem

        nb = self.neighbours()
        for i, p in enumerate(self.parity):
            if not p:
                continue
            # RDKit chirality is defined relative to bond order around the atom; we express parity
            # relative to ascending neighbour position. Permutation parity converts between them.
            atom = mol.GetAtomWithIdx(i)
            rd_order = [b.GetOtherAtomIdx(i) for b in atom.GetBonds()]
            ref = sorted(nb[i])
            perm = [ref.index(x) for x in rd_order]
            inv = sum(1 for a in range(len(perm)) for b in range(a + 1, len(perm)) if perm[a] > perm[b])
            sign = p if inv % 2 == 0 else -p
            atom.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW if sign > 0
                              else Chem.ChiralType.CHI_TETRAHEDRAL_CW)
        for (i, j), (a, b, kind) in self.db_stereo.items():
            bond = mol.GetBondBetweenAtoms(int(i), int(j))
            if bond is None or bond.GetBondType() != Chem.BondType.DOUBLE:
                continue
            bond.SetStereoAtoms(int(a), int(b))
            bond.SetStereo(Chem.BondStereo.STEREOCIS if kind == "cis" else Chem.BondStereo.STEREOTRANS)

    # ------------------------------------------------------------------ constructors
    @classmethod
    def from_rdkit(cls, mol, ids: Sequence[Hashable] | None = None) -> "HeavyGraph":
        """Heavy-atom graph from an RDKit molecule (explicit H atoms are folded into counts)."""
        from rdkit import Chem

        heavy = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        pos = {idx: k for k, idx in enumerate(heavy)}
        elements, hcounts, charges, parity = [], [], [], []
        for idx in heavy:
            a = mol.GetAtomWithIdx(idx)
            elements.append(a.GetSymbol())
            hcounts.append(a.GetTotalNumHs(includeNeighbors=True))
            charges.append(a.GetFormalCharge())
        bonds = []
        for b in mol.GetBonds():
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            if i in pos and j in pos:
                if b.GetIsAromatic():
                    o = 4
                else:
                    o = {Chem.BondType.SINGLE: 1, Chem.BondType.DOUBLE: 2,
                         Chem.BondType.TRIPLE: 3}.get(b.GetBondType(), 1)
                bonds.append((pos[i], pos[j], o))
        g = cls(elements, hcounts, bonds, charges, list(ids) if ids is not None else heavy)
        # tetrahedral parity relative to ascending neighbour positions
        nb = g.neighbours()
        par = [0] * g.n
        for idx in heavy:
            a = mol.GetAtomWithIdx(idx)
            tag = a.GetChiralTag()
            if tag not in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW):
                continue
            k = pos[idx]
            rd_order = [pos[b.GetOtherAtomIdx(idx)] for b in a.GetBonds()
                        if b.GetOtherAtomIdx(idx) in pos]
            ref = sorted(nb[k])
            if len(rd_order) != len(ref):
                continue
            perm = [ref.index(x) for x in rd_order]
            inv = sum(1 for x in range(len(perm)) for y in range(x + 1, len(perm)) if perm[x] > perm[y])
            s = 1 if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW else -1
            par[k] = s if inv % 2 == 0 else -s
        g.parity = par
        dbs = {}
        cip = None
        for b in mol.GetBonds():
            st = b.GetStereo()
            if st not in (Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOTRANS,
                          Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOE):
                continue
            i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
            sa = list(b.GetStereoAtoms())
            if len(sa) != 2 or not all(x in pos for x in (i, j, *sa)):
                continue
            if st in (Chem.BondStereo.STEREOCIS, Chem.BondStereo.STEREOTRANS):
                kind = "cis" if st == Chem.BondStereo.STEREOCIS else "trans"
            else:
                # E/Z refer to the highest-CIP-ranked neighbour on each side; the stored stereo
                # atoms may be other neighbours. Each side where they differ flips cis/trans.
                if cip is None:
                    Chem.AssignStereochemistry(mol, cleanIt=False, force=True)
                    cip = [int(a.GetProp("_CIPRank")) if a.HasProp("_CIPRank") else 0
                           for a in mol.GetAtoms()]
                kind = "cis" if st == Chem.BondStereo.STEREOZ else "trans"
                for end, ref in ((i, sa[0]), (j, sa[1])):
                    other = [n.GetIdx() for n in mol.GetAtomWithIdx(end).GetNeighbors()
                             if n.GetIdx() not in (i, j) and n.GetAtomicNum() > 1]
                    if not other:
                        continue
                    top = max(other, key=lambda x: cip[x])
                    if top != ref:
                        kind = "trans" if kind == "cis" else "cis"
            dbs[(pos[i], pos[j])] = (pos[sa[0]], pos[sa[1]], kind)
        g.db_stereo = dbs
        return g

    @classmethod
    def from_smiles(cls, smiles: str) -> "HeavyGraph":
        """Convenience for tests and data preparation only (not a consumer path)."""
        from rdkit import Chem

        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"unparseable SMILES: {smiles}")
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
        return cls.from_rdkit(mol)
