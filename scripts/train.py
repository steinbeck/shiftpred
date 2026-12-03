#!/usr/bin/env python3
"""Train the local MPNN on per-atom 13C records (ponder or Draco; never Sheldon, D-002).

  train.py --records data/nsdb_records.jsonl.gz --splits data/splits/nsdb_v1.tsv --out artefacts/models/m0
Options: --hidden --layers --epochs --lr --seed --loss {t,l1} --no-solvent --no-stereo --frac (learning curves)
Writes: model.pt, config.json, history.tsv, preds_valid.tsv, preds_test.tsv
"""
import argparse
import gzip
import json
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from shiftpred.featurize import featurize_mol, solvent_onehot  # noqa: E402
from shiftpred.graph import HeavyGraph  # noqa: E402
from shiftpred.model import ShiftMPNN, student_t_nll  # noqa: E402


def load(records, splits, stereo, frac, seed, fold=None, nfolds=5):
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    split_of = {}
    for line in open(splits):
        if line.startswith("rec_id"):
            continue
        rid, _, skey, sp = line.rstrip("\n").split("\t")
        if fold is not None and sp == "train":
            # scaffold-grouped k-fold inside the training split: held-out fold -> "oof"
            if int(skey[:8], 16) % nfolds == fold:
                sp = "oof"
        split_of[rid] = sp
    data = {"train": [], "valid": [], "test": [], "oof": []}
    cache = {}
    rng = random.Random(seed)
    with gzip.open(records, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            sp = split_of.get(r["rec_id"])
            if sp is None:
                continue
            if sp == "train" and frac < 1.0 and rng.random() > frac:
                continue
            key = (r["smiles"], stereo)
            if key not in cache:
                m = Chem.MolFromSmiles(r["smiles"])
                if m is None:
                    continue
                g = HeavyGraph.from_rdkit(m)
                mol, status = g.to_rdkit()
                cache[key] = featurize_mol(mol, stereo=stereo)
            f = cache[key]
            atoms = np.array(r["atoms"], dtype=np.int64)
            keep = np.array([("mult_mismatch" not in fl) for fl in r["flags"]], dtype=bool)
            if sp == "oof":
                keep[:] = True  # predict every atom of held-out records (data-quality screening)
            data[sp].append({"f": f, "atoms": atoms[keep], "y": np.array(r["shifts"], np.float32)[keep],
                             "solv": solvent_onehot(r.get("solvent")), "rec_id": r["rec_id"],
                             "solvent": r.get("solvent")})
    return data


def load_aux(path, stereo, max_n=None):
    """Unassigned spectra (build_nmrexp_train.py): features + env ids + sorted observed shifts."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            m = Chem.MolFromSmiles(r["smiles"])
            if m is None:
                continue
            g = HeavyGraph.from_rdkit(m)
            mol, _ = g.to_rdkit()
            try:
                f = featurize_mol(mol, stereo=stereo)
            except Exception:  # noqa: BLE001
                continue
            if len(r["env"]) != f["x"].shape[0]:
                continue  # explicit (isotopic) H atoms in the SMILES: atom lists differ, skip
            out.append({"f": f, "env": np.array(r["env"], np.int64), "obs": np.array(r["obs"], np.float32),
                        "solv": solvent_onehot(r.get("solvent")), "rec_id": r["rec_id"]})
            if max_n and len(out) >= max_n:
                break
    return out


def load_distill(path, stereo, max_n=None):
    """Teacher-labelled molecules (teacher_labels.py): features + carbon indices + teacher means."""
    from rdkit import Chem, RDLogger

    RDLogger.DisableLog("rdApp.*")
    out = []
    with gzip.open(path, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            m = Chem.MolFromSmiles(r["smiles"])
            if m is None:
                continue
            mol, _ = HeavyGraph.from_rdkit(m).to_rdkit()
            try:
                f = featurize_mol(mol, stereo=stereo)
            except Exception:  # noqa: BLE001
                continue
            if max(r["atoms"]) >= f["x"].shape[0]:
                continue
            out.append({"f": f, "atoms": np.array(r["atoms"], np.int64), "y": np.array(r["mu"], np.float32),
                        "solv": solvent_onehot(None), "rec_id": "teacher"})
            if max_n and len(out) >= max_n:
                break
    return out


def aux_loss(model, items, device):
    """Sorted-matching L1 between per-environment mean predictions and sorted observed shifts."""
    xs, eis, eas, solv = [], [], [], []
    off = 0
    offs = []
    for it in items:
        f = it["f"]
        n = f["x"].shape[0]
        xs.append(f["x"]); eis.append(f["edge_index"] + off); eas.append(f["edge_attr"])
        solv.append(np.repeat(it["solv"][None, :], n, axis=0))
        offs.append(off)
        off += n
    t = lambda a, dt=torch.float32: torch.as_tensor(np.concatenate(a), dtype=dt, device=device)  # noqa: E731
    mu, _ = model(t(xs), torch.as_tensor(np.concatenate(eis, axis=1), device=device), t(eas), t(solv))
    losses = []
    for it, o in zip(items, offs):
        env = torch.as_tensor(it["env"], device=device)
        sel = env >= 0
        ids = env[sel]
        k = int(ids.max().item()) + 1
        sums = torch.zeros(k, device=device).index_add_(0, ids, mu[o:o + len(env)][sel])
        cnt = torch.zeros(k, device=device).index_add_(0, ids, torch.ones_like(ids, dtype=torch.float32))
        pred = torch.sort(sums / cnt).values
        obs = torch.as_tensor(it["obs"], device=device)
        losses.append((pred - obs).abs().mean())
    return torch.stack(losses).mean()


def collate(items, device):
    xs, eis, eas, solv, idx, ys, owner = [], [], [], [], [], [], []
    off = 0
    for k, it in enumerate(items):
        f = it["f"]
        n = f["x"].shape[0]
        xs.append(f["x"])
        eis.append(f["edge_index"] + off)
        eas.append(f["edge_attr"])
        solv.append(np.repeat(it["solv"][None, :], n, axis=0))
        idx.append(it["atoms"] + off)
        ys.append(it["y"])
        owner.append(np.full(len(it["atoms"]), k))
        off += n
    t = lambda a, dt=torch.float32: torch.as_tensor(np.concatenate(a), dtype=dt, device=device)  # noqa: E731
    return (t(xs), torch.as_tensor(np.concatenate(eis, axis=1), device=device), t(eas), t(solv),
            t(idx, torch.long), t(ys), np.concatenate(owner))


def evaluate(model, items, device, bs=256):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(items), bs):
            chunk = items[i:i + bs]
            x, ei, ea, sv, idx, y, owner = collate(chunk, device)
            mu, ls = model(x, ei, ea, sv)
            mu, s = mu[idx].cpu().numpy(), torch.exp(ls[idx]).cpu().numpy()
            yy = y.cpu().numpy()
            pos = 0
            for k, it in enumerate(chunk):
                for j, a in enumerate(it["atoms"]):
                    out.append((it["rec_id"], int(a), float(yy[pos]), float(mu[pos]), float(s[pos])))
                    pos += 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=5)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--loss", choices=["t", "l1"], default="t")
    ap.add_argument("--no-solvent", action="store_true")
    ap.add_argument("--no-stereo", action="store_true")
    ap.add_argument("--frac", type=float, default=1.0)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--aux", default=None, help="unassigned spectra JSONL.gz (sorted-matching loss)")
    ap.add_argument("--aux-weight", type=float, default=0.5)
    ap.add_argument("--aux-max", type=int, default=None)
    ap.add_argument("--distill", default=None, help="teacher labels JSONL.gz (mean-matching L1 term)")
    ap.add_argument("--distill-weight", type=float, default=1.0)
    ap.add_argument("--fold", type=int, default=None)
    ap.add_argument("--nfolds", type=int, default=5)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    random.seed(a.seed)
    torch.set_num_threads(a.threads)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    data = load(a.records, a.splits, not a.no_stereo, a.frac, a.seed, a.fold, a.nfolds)
    aux = load_aux(a.aux, not a.no_stereo, a.aux_max) if a.aux else []
    dist = load_distill(a.distill, not a.no_stereo) if a.distill else []
    if dist:
        print("distill molecules", len(dist), flush=True)
    print({k: len(v) for k, v in data.items()}, "aux", len(aux), f"load {time.time() - t0:.0f}s", flush=True)
    model = ShiftMPNN(a.hidden, a.layers, use_solvent=not a.no_solvent).to(device)
    ally = np.concatenate([it["y"] for it in data["train"]])
    model.y_mean.fill_(float(ally.mean()))
    model.y_std.fill_(float(ally.std()))
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-5)
    steps = a.epochs * ((len(data["train"]) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.05)
    hist = open(os.path.join(a.out, "history.tsv"), "w")
    hist.write("epoch\ttrain_loss\tvalid_mae\tseconds\n")
    best, best_state = 1e9, None
    for ep in range(a.epochs):
        model.train()
        random.shuffle(data["train"])
        tl, nb = 0.0, 0
        for i in range(0, len(data["train"]), a.bs):
            x, ei, ea, sv, idx, y, _ = collate(data["train"][i:i + a.bs], device)
            mu, ls = model(x, ei, ea, sv)
            mu, ls = mu[idx], ls[idx]
            loss = student_t_nll(y, mu, ls) if a.loss == "t" else (y - mu).abs().mean()
            if aux:
                loss = loss + a.aux_weight * aux_loss(model, random.sample(aux, min(a.bs, len(aux))), device)
            if dist:
                xd, eid, ead, svd, idxd, yd, _ = collate(random.sample(dist, min(2 * a.bs, len(dist))), device)
                mud, _ = model(xd, eid, ead, svd)
                loss = loss + a.distill_weight * (mud[idxd] - yd).abs().mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tl += float(loss.detach())
            nb += 1
        ev = evaluate(model, data["valid"], device)
        mae = float(np.mean([abs(p[2] - p[3]) for p in ev]))
        hist.write(f"{ep}\t{tl / nb:.4f}\t{mae:.4f}\t{time.time() - t0:.0f}\n")
        hist.flush()
        print(f"ep {ep} loss {tl / nb:.4f} valid MAE {mae:.4f} t {time.time() - t0:.0f}s", flush=True)
        if mae < best:
            best = mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    torch.save(best_state, os.path.join(a.out, "model.pt"))
    cfg = vars(a) | {"best_valid_mae": best, "n_train": len(data["train"])}
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    for sp in ("valid", "test", "oof"):
        if not data[sp]:
            continue
        ev = evaluate(model, data[sp], device)
        with open(os.path.join(a.out, f"preds_{sp}.tsv"), "w") as f:
            f.write("rec_id\tatom\ty\tmu\tsigma\n")
            for p in ev:
                f.write("%s\t%d\t%.3f\t%.3f\t%.3f\n" % p)
        print(sp, "MAE", round(float(np.mean([abs(p[2] - p[3]) for p in ev])), 4), flush=True)


if __name__ == "__main__":
    main()
