"""Bulk 13C prediction with the accurate tier (or the fast tier) over an SDF or SMILES file.

Meant for cluster arrays (e.g. predicting a whole structure collection such as COCONUT): every
task reads the same input, keeps only its share of the records and writes its own output file.

    python predict_bulk.py IN.sdf.gz OUT_PREFIX [--part I --nparts N] [--id-field coconut_id]
    python predict_bulk.py IN.smi    OUT_PREFIX [--part I --nparts N]      # SMILES [id] per line

Under Slurm, --part/--nparts default to SLURM_ARRAY_TASK_ID / SLURM_ARRAY_TASK_COUNT (with
SLURM_ARRAY_TASK_MIN subtracted). Record k belongs to part k % N, so parts are balanced and the
union of all parts is the input exactly once.

Output (gzip TSV, one row per carbon): OUT_PREFIX.partI.tsv.gz with columns
    mol_id  atom_idx  shift  sigma  status  support
atom_idx is the 0-based index of the carbon in the molecule as read (SDF atom number = atom_idx + 1;
explicit H atoms in the SDF keep their positions and are skipped). shift/sigma in ppm, rounded to
0.01. The first lines are comments (#) with package version, tier, model sha256 and options.
Skipped records (unparsable, more than --max-heavy heavy atoms, no carbon) go to
OUT_PREFIX.partI.skipped.tsv with a reason, so every input record is accounted for.

Accurate tier: torch on CPU, one thread per process (set OMP_NUM_THREADS=1); about 7 ms per
COCONUT-sized molecule on one Draco core. Fast tier (--tier fast): integers from the table,
sigma from the table, radius instead of support.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import sys
import time


def records(path, id_field):
    """Yield (index, mol_id, rdkit_mol_or_None) for every record of an SDF(.gz) or SMILES file."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    opener = gzip.open if path.endswith(".gz") else open
    base = path[:-3] if path.endswith(".gz") else path
    if base.endswith((".sdf", ".sd", ".mol")):
        with opener(path, "rb") as fh:
            for k, mol in enumerate(Chem.ForwardSDMolSupplier(fh, removeHs=False, sanitize=True)):
                mid = None
                if mol is not None:
                    if id_field and mol.HasProp(id_field):
                        mid = mol.GetProp(id_field)
                    elif mol.HasProp("_Name") and mol.GetProp("_Name").strip():
                        mid = mol.GetProp("_Name").strip()
                yield k, mid or f"rec{k}", mol
    else:
        with opener(path, "rt") as fh:
            for k, line in enumerate(fh):
                parts = line.split()
                if not parts:
                    yield k, f"rec{k}", None
                    continue
                mol = Chem.MolFromSmiles(parts[0])
                if mol is not None:
                    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
                yield k, parts[1] if len(parts) > 1 else f"rec{k}", mol


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("out_prefix")
    ap.add_argument("--tier", choices=["accurate", "fast"], default="accurate")
    ap.add_argument("--part", type=int, default=None)
    ap.add_argument("--nparts", type=int, default=None)
    ap.add_argument("--id-field", default=None, help="SDF property holding the molecule id (default: title line)")
    ap.add_argument("--solvent", default=None, help="CDCl3, CD3OD, DMSO, ... (default: unknown, as in the fast-tier table)")
    ap.add_argument("--max-heavy", type=int, default=120)
    ap.add_argument("--block", type=int, default=1000, help="molecules per prediction block")
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args(argv)

    if a.part is None:
        tid = os.environ.get("SLURM_ARRAY_TASK_ID")
        a.part = int(tid) - int(os.environ.get("SLURM_ARRAY_TASK_MIN", "0")) if tid else 0
    if a.nparts is None:
        a.nparts = int(os.environ.get("SLURM_ARRAY_TASK_COUNT", "1"))
    if not 0 <= a.part < a.nparts:
        sys.exit(f"part {a.part} outside 0..{a.nparts - 1}")

    import shiftpred
    from shiftpred.graph import HeavyGraph

    if a.tier == "accurate":
        import torch

        torch.set_num_threads(a.threads)
        model = shiftpred.load_accurate()
        model_file = os.path.join(shiftpred.MODEL_DIR, "accurate", "model.pt")
    else:
        model = shiftpred.load_fast()
        model_file = os.path.join(shiftpred.MODEL_DIR, "fast", "table.spft")

    out_path = f"{a.out_prefix}.part{a.part}.tsv.gz"
    skip_path = f"{a.out_prefix}.part{a.part}.skipped.tsv"
    n_mol = n_c = n_skip = 0
    t0 = time.time()
    with gzip.open(out_path, "wt") as out, open(skip_path, "w") as skip:
        out.write(f"# shiftpred {shiftpred.__version__} tier {a.tier} model sha256 {sha256(model_file)}\n")
        out.write(f"# input {os.path.basename(a.input)} part {a.part}/{a.nparts} solvent {a.solvent} "
                  f"max_heavy {a.max_heavy}\n")
        out.write("mol_id\tatom_idx\tshift\tsigma\tstatus\tsupport\n")
        skip.write("mol_id\trecord\treason\n")

        def flush(batch):
            nonlocal n_mol, n_c
            if not batch:
                return
            if a.tier == "accurate":
                res = model.predict_many([g for _, g in batch], [a.solvent] * len(batch))
                for (mid, g), r in zip(batch, res):
                    for idx, v in r.items():
                        out.write(f"{mid}\t{idx}\t{v['shift']:.2f}\t{v['sigma']:.2f}\t{v['status']}\t{v['support']}\n")
                        n_c += 1
            else:
                for mid, g in batch:
                    for idx, v in model.predict(g).items():
                        out.write(f"{mid}\t{idx}\t{v['shift_cppm'] / 100:.2f}\t{v['sigma_cppm'] / 100:.2f}\t"
                                  f"{v['status']}\t{v['radius']}\n")
                        n_c += 1
            n_mol += len(batch)
            batch.clear()

        batch = []
        for k, mid, mol in records(a.input, a.id_field):
            if k % a.nparts != a.part:
                continue
            if mol is None:
                skip.write(f"{mid}\t{k}\tunparsable\n"); n_skip += 1
                continue
            heavy = sum(1 for at in mol.GetAtoms() if at.GetAtomicNum() > 1)
            if heavy > a.max_heavy:
                skip.write(f"{mid}\t{k}\tmore than {a.max_heavy} heavy atoms ({heavy})\n"); n_skip += 1
                continue
            if not any(at.GetAtomicNum() == 6 for at in mol.GetAtoms()):
                skip.write(f"{mid}\t{k}\tno carbon\n"); n_skip += 1
                continue
            try:
                g = HeavyGraph.from_rdkit(mol)
            except Exception as exc:  # noqa: BLE001 - every record must be accounted for
                skip.write(f"{mid}\t{k}\tgraph: {str(exc).splitlines()[0][:80]}\n"); n_skip += 1
                continue
            batch.append((mid, g))
            if len(batch) >= a.block:
                flush(batch)
        flush(batch)
    dt = time.time() - t0
    print(f"part {a.part}/{a.nparts}: {n_mol} molecules, {n_c} carbons, {n_skip} skipped, "
          f"{dt:.0f} s ({1000 * dt / max(n_mol, 1):.2f} ms/molecule) -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
