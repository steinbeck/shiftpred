"""Chemistry helpers shared by data preparation, benchmarking and the predictors (RDKit-based)."""
from __future__ import annotations

import hashlib

FINE_CLASSES = [
    "sp3 CH3", "sp3 CH2", "sp3 CH", "sp3 C",
    "sp3 CH3-X", "sp3 CH2-X", "sp3 CH-X", "sp3 C-X",
    "olefinic", "aromatic CH", "aromatic C", "C=X", "sp",
]
COARSE_OF = {
    "sp3 CH3": "sp3", "sp3 CH2": "sp3", "sp3 CH": "sp3", "sp3 C": "sp3",
    "sp3 CH3-X": "sp3-X", "sp3 CH2-X": "sp3-X", "sp3 CH-X": "sp3-X", "sp3 C-X": "sp3-X",
    "olefinic": "olefinic", "aromatic CH": "aromatic", "aromatic C": "aromatic",
    "C=X": "C=X", "sp": "sp",
}
HETERO = {7, 8, 9, 15, 16, 17, 35, 53, 14, 5, 34}


def carbon_class(atom) -> str:
    """Fine carbon class of an RDKit carbon atom (molecule must be sanitised)."""
    from rdkit import Chem

    if atom.GetIsAromatic():
        return "aromatic CH" if atom.GetTotalNumHs() > 0 else "aromatic C"
    doubles_to = []
    triple = False
    for b in atom.GetBonds():
        bt = b.GetBondType()
        if bt == Chem.BondType.TRIPLE:
            triple = True
        elif bt == Chem.BondType.DOUBLE:
            doubles_to.append(b.GetOtherAtom(atom).GetAtomicNum())
    if triple or len(doubles_to) >= 2:
        return "sp"
    if doubles_to:
        return "olefinic" if doubles_to[0] == 6 else "C=X"
    h = atom.GetTotalNumHs()
    x = any(n.GetAtomicNum() in HETERO for n in atom.GetNeighbors())
    base = {3: "sp3 CH3", 2: "sp3 CH2", 1: "sp3 CH", 0: "sp3 C"}.get(h, "sp3 CH3")
    if h >= 4:
        base = "sp3 CH3"
    return base + ("-X" if x else "")


def ik1(inchikey: str) -> str:
    """First (constitution) block of an InChIKey."""
    return inchikey.split("-")[0] if inchikey else ""


def mol_inchikey(mol) -> str:
    from rdkit import Chem

    try:
        return Chem.MolToInchiKey(mol) or ""
    except Exception:  # noqa: BLE001
        return ""


def canonical_order(mol):
    """Return (smiles, order) where order[k] = original atom index of the k-th atom in `smiles`.

    Parsing `smiles` with RDKit yields atoms in exactly this order, so per-atom data stored
    against canonical positions can be re-attached without atom maps.
    """
    from rdkit import Chem

    smi = Chem.MolToSmiles(mol)
    order = [int(x) for x in mol.GetProp("_smilesAtomOutputOrder").strip("[]").split(",") if x != ""]
    return smi, order


def murcko_scaffold(mol, generic: bool = False) -> str:
    from rdkit import Chem
    from rdkit.Chem.Scaffolds import MurckoScaffold

    try:
        core = MurckoScaffold.GetScaffoldForMol(mol)
        if generic:
            core = MurckoScaffold.MakeScaffoldGeneric(core)
        return Chem.MolToSmiles(core)
    except Exception:  # noqa: BLE001
        return ""


def symmetry_classes(mol) -> list[int]:
    """Topological equivalence classes (stereo-aware canonical ranks without tie breaking)."""
    from rdkit import Chem

    return list(Chem.CanonicalRankAtoms(mol, breakTies=False, includeChirality=True))


def stable_hash(text: str, n: int = 16) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:n]
