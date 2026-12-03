"""Atom/bond features for the local message-passing model (accurate tier).

Features depend only on the heavy-atom graph with explicit H counts (no 3D, no valence-inferred
H). Aromaticity is re-perceived by RDKit from the graph, so Kekulé and aromatic inputs coincide.
Every feature is invariant to atom renumbering (no chiral tags relative to atom order: stereo
enters as CIP labels R/S; bond features have E/Z slots).

Known limitation of the shipped models (E-023): the E/Z slots are always zero. HeavyGraph.to_rdkit
sets STEREOCIS/STEREOTRANS on double bonds, and the legacy AssignStereochemistry(cleanIt=True)
call in featurize_mol clears them because no bond directions are set. Training used the same
path, so models and features are consistent; fixing it changes the features and needs retraining.
"""
from __future__ import annotations

import numpy as np

ELEMENTS = ["C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "B", "Se"]
SOLVENTS = ["CDCl3", "CD3OD", "DMSO", "C6D6", "Acetone", "CD3CN", "CD2Cl2", "Pyr", "D2O", "other"]


def _onehot(v, choices):
    out = [0.0] * (len(choices) + 1)
    out[choices.index(v) if v in choices else len(choices)] = 1.0
    return out


def atom_features(atom, ring_info, stereo: bool = True) -> list[float]:
    from rdkit import Chem

    idx = atom.GetIdx()
    f = []
    f += _onehot(atom.GetSymbol(), ELEMENTS)
    f += _onehot(min(atom.GetTotalNumHs(), 4), [0, 1, 2, 3, 4])
    f += _onehot(min(atom.GetDegree(), 5), [0, 1, 2, 3, 4, 5])
    f += _onehot(atom.GetFormalCharge(), [-1, 0, 1])
    f += [1.0 if atom.GetIsAromatic() else 0.0]
    hyb = atom.GetHybridization()
    f += _onehot(hyb, [Chem.HybridizationType.SP, Chem.HybridizationType.SP2, Chem.HybridizationType.SP3])
    nrings = ring_info.NumAtomRings(idx)
    f += _onehot(min(nrings, 3), [0, 1, 2, 3])
    f += [1.0 if ring_info.IsAtomInRingOfSize(idx, k) else 0.0 for k in (3, 4, 5, 6, 7)]
    f += [1.0 if nrings and not any(ring_info.IsAtomInRingOfSize(idx, k) for k in range(3, 8)) else 0.0]
    if stereo:
        cip = atom.GetProp("_CIPCode") if atom.HasProp("_CIPCode") else ""
        f += [1.0 if cip == "R" else 0.0, 1.0 if cip == "S" else 0.0,
              1.0 if atom.HasProp("_ChiralityPossible") and not cip else 0.0]
    else:
        f += [0.0, 0.0, 0.0]
    return f


def bond_features(bond, ring_info, stereo: bool = True) -> list[float]:
    from rdkit import Chem

    bt = bond.GetBondType()
    f = _onehot(bt, [Chem.BondType.SINGLE, Chem.BondType.DOUBLE, Chem.BondType.TRIPLE, Chem.BondType.AROMATIC])
    f += [1.0 if bond.GetIsConjugated() else 0.0, 1.0 if bond.IsInRing() else 0.0]
    bidx = bond.GetIdx()
    f += [1.0 if ring_info.IsBondInRingOfSize(bidx, k) else 0.0 for k in (3, 4, 5, 6, 7)]
    st = bond.GetStereo() if stereo else Chem.BondStereo.STEREONONE
    f += [1.0 if st in (Chem.BondStereo.STEREOZ, Chem.BondStereo.STEREOCIS) else 0.0,
          1.0 if st in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOTRANS) else 0.0]
    return f


N_ATOM_FEAT = (len(ELEMENTS) + 1) + 6 + 7 + 4 + 1 + 4 + 5 + 5 + 1 + 3
N_BOND_FEAT = 5 + 2 + 5 + 2


def featurize_mol(mol, stereo: bool = True):
    """Return dict with x [n, A], edge_index [2, 2m], edge_attr [2m, B], is_c [n]."""
    from rdkit import Chem

    if stereo:
        Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    ri = mol.GetRingInfo()
    if not ri.NumRings() and mol.GetNumBonds():
        Chem.FastFindRings(mol)
        ri = mol.GetRingInfo()
    x = np.array([atom_features(a, ri, stereo) for a in mol.GetAtoms()], dtype=np.float32)
    src, dst, ea = [], [], []
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bf = bond_features(b, ri, stereo)
        src += [i, j]
        dst += [j, i]
        ea += [bf, bf]
    edge_index = np.array([src, dst], dtype=np.int64) if src else np.zeros((2, 0), np.int64)
    edge_attr = np.array(ea, dtype=np.float32) if ea else np.zeros((0, N_BOND_FEAT), np.float32)
    is_c = np.array([a.GetSymbol() == "C" for a in mol.GetAtoms()], dtype=bool)
    assert x.shape[1] == N_ATOM_FEAT, (x.shape, N_ATOM_FEAT)
    return {"x": x, "edge_index": edge_index, "edge_attr": edge_attr, "is_c": is_c}


def solvent_onehot(solvent: str | None) -> np.ndarray:
    """One-hot solvent; unknown/unreported solvent -> all zeros (no solvent information)."""
    if not solvent:
        return np.zeros(len(SOLVENTS), dtype=np.float32)
    v = solvent if solvent in SOLVENTS else "other"
    return np.array(_onehot(v, SOLVENTS)[:-1], dtype=np.float32)
