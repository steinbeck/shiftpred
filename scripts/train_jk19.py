#!/usr/bin/env python3
"""Reimplementation of the Jonas & Kuhn 2019 graph-convolutional 13C model (J. Cheminf. 11:50),
retrained on our split. Built from the paper text (PMC6684566):
- explicit-H molecular graph; 4 adjacency matrices G1, G1.5, G2, G3, each normalised
  G~ = r^-1/2 (G + I) r^-1/2 (r = row sums);
- 10 residual graph-convolution layers of 2048 features, L~(n+1) = ReLU(sum_b G~_b L(n) W_b(n)),
  L(n+1) = L~(n+1) + L(n) (all layers but the first);
- per-atom heads: mean = 3 fully connected residual blocks + linear; uncertainty = two 128-unit
  linear layers; ReLU throughout; loss (y-mu)^2 / (2 sigma^2) + sigma.
Deviations (documented in DECISIONS): element set and maximum atom count extended to cover our
data (paper: {H,C,O,N,P,S,F,Cl}, <= 64 atoms incl. H); per-atom input features follow Table 1 where
the text lists them (atomic number, valence, aromaticity, hybridisation, formal charge, default
valence, ring membership 3-7); optimiser settings are not given in the paper (Adam, lr 1e-4).

  train_jk19.py --records R.jsonl.gz --splits S.tsv --out DIR [--width 2048 --layers 10 --epochs 100]
"""
import argparse
import gzip
import json
import os
import random
import time

import numpy as np
import torch
from torch import nn

ELEM = ["H", "C", "N", "O", "S", "P", "F", "Cl", "Br", "I", "Si", "B", "Se"]
MAXA = 160


def feats(mol):
    from rdkit import Chem

    pt = Chem.GetPeriodicTable()
    out = []
    ri = mol.GetRingInfo()
    for a in mol.GetAtoms():
        f = [0.0] * (len(ELEM) + 1)
        f[ELEM.index(a.GetSymbol()) if a.GetSymbol() in ELEM else len(ELEM)] = 1.0
        v = [0.0] * 6
        tv = a.GetTotalValence()
        if 1 <= tv <= 6:
            v[tv - 1] = 1.0
        f += v
        f += [1.0 if a.GetIsAromatic() else 0.0]
        hy = a.GetHybridization()
        f += [1.0 if hy == h else 0.0 for h in (Chem.HybridizationType.SP, Chem.HybridizationType.SP2,
                                                  Chem.HybridizationType.SP3)]
        f += [1.0 if a.GetFormalCharge() == q else 0.0 for q in (-1, 0, 1)]
        dv = [0.0] * 6
        d = pt.GetDefaultValence(a.GetAtomicNum())
        if 1 <= d <= 6:
            dv[d - 1] = 1.0
        f += dv
        f += [1.0 if ri.IsAtomInRingOfSize(a.GetIdx(), k) else 0.0 for k in range(3, 8)]
        out.append(f)
    return np.array(out, np.float32)


def adjacency(mol):
    from rdkit import Chem

    n = mol.GetNumAtoms()
    G = np.zeros((4, n, n), np.float32)
    kind = {Chem.BondType.SINGLE: 0, Chem.BondType.AROMATIC: 1, Chem.BondType.DOUBLE: 2, Chem.BondType.TRIPLE: 3}
    for b in mol.GetBonds():
        k = kind.get(b.GetBondType(), 0)
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        G[k, i, j] = G[k, j, i] = 1.0
    G = G + np.eye(n, dtype=np.float32)[None]
    r = G.sum(-1)
    rs = 1.0 / np.sqrt(r)
    return G * rs[:, :, None] * rs[:, None, :]


def prep(smiles):
    from rdkit import Chem

    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return None
    mh = Chem.AddHs(m)  # heavy atoms keep indices 0..n_heavy-1
    if mh.GetNumAtoms() > MAXA:
        return None
    return feats(mh), adjacency(mh)


class JK19(nn.Module):
    def __init__(self, nin, width=2048, layers=10):
        super().__init__()
        self.W = nn.ModuleList()
        dims = [nin] + [width] * layers
        for l in range(layers):
            self.W.append(nn.ModuleList([nn.Linear(dims[l], dims[l + 1], bias=(b == 0)) for b in range(4)]))
        self.res = nn.ModuleList([nn.Sequential(nn.Linear(width, width), nn.ReLU(), nn.Linear(width, width))
                                  for _ in range(3)])
        self.out = nn.Linear(width, 1)
        self.unc = nn.Sequential(nn.Linear(width, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(), nn.Linear(128, 1))
        self.register_buffer("y_mean", torch.tensor(100.0))
        self.register_buffer("y_std", torch.tensor(50.0))

    def forward(self, X, G, mask):
        L = X
        for li, Wb in enumerate(self.W):
            Lt = sum(torch.bmm(G[:, b], Wb[b](L)) for b in range(4))
            Lt = torch.relu(Lt)
            L = Lt + L if li > 0 else Lt
            L = L * mask[..., None]
        h = L
        for blk in self.res:
            h = torch.relu(h + blk(h))
        mu = self.out(h)[..., 0] * self.y_std + self.y_mean
        sigma = nn.functional.softplus(self.unc(L)[..., 0]) + 1e-3
        return mu, sigma


def batchify(items, device):
    B = len(items)
    M = max(it["X"].shape[0] for it in items)
    F = items[0]["X"].shape[1]
    X = np.zeros((B, M, F), np.float32)
    G = np.zeros((B, 4, M, M), np.float32)
    mask = np.zeros((B, M), np.float32)
    bi, ai, ys = [], [], []
    for k, it in enumerate(items):
        n = it["X"].shape[0]
        X[k, :n] = it["X"]
        G[k, :, :n, :n] = it["G"]
        mask[k, :n] = 1
        bi += [k] * len(it["atoms"])
        ai += list(it["atoms"])
        ys += list(it["y"])
    t = lambda a: torch.as_tensor(a, device=device)  # noqa: E731
    return t(X), t(G), t(mask), t(np.array(bi)), t(np.array(ai)), t(np.array(ys, np.float32))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", required=True)
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--width", type=int, default=2048)
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    random.seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    split = {}
    for line in open(a.splits):
        if not line.startswith("rec_id"):
            f = line.rstrip("\n").split("\t")
            split[f[0]] = f[3]
    data = {"train": [], "valid": [], "test": []}
    cache = {}
    with gzip.open(a.records, "rt") as fh:
        for line in fh:
            r = json.loads(line)
            sp = split.get(r["rec_id"])
            if not sp:
                continue
            if r["smiles"] not in cache:
                cache[r["smiles"]] = prep(r["smiles"])
            p = cache[r["smiles"]]
            if p is None:
                continue
            keep = [i for i, fl in enumerate(r["flags"]) if "mult_mismatch" not in fl]
            data[sp].append({"X": p[0], "G": p[1], "atoms": np.array([r["atoms"][i] for i in keep]),
                             "y": np.array([r["shifts"][i] for i in keep], np.float32), "rec_id": r["rec_id"]})
    print({k: len(v) for k, v in data.items()}, flush=True)
    model = JK19(data["train"][0]["X"].shape[1], a.width, a.layers).to(dev)
    ally = np.concatenate([it["y"] for it in data["train"]])
    model.y_mean.fill_(float(ally.mean()))
    model.y_std.fill_(float(ally.std()))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    best, best_state = 1e9, None
    t0 = time.time()

    def run_eval(items):
        model.eval()
        res = []
        with torch.no_grad():
            for i in range(0, len(items), 64):
                ch = items[i:i + 64]
                X, G, m, bi, ai, y = batchify(ch, dev)
                mu, s = model(X, G, m)
                mu, s = mu[bi, ai].cpu().numpy(), s[bi, ai].cpu().numpy()
                k = 0
                for it in ch:
                    for at, yy in zip(it["atoms"], it["y"]):
                        res.append((it["rec_id"], int(at), float(yy), float(mu[k]), float(s[k])))
                        k += 1
        return res

    for ep in range(a.epochs):
        model.train()
        random.shuffle(data["train"])
        tl = 0.0
        for i in range(0, len(data["train"]), a.bs):
            X, G, m, bi, ai, y = batchify(data["train"][i:i + a.bs], dev)
            mu, s = model(X, G, m)
            mu, s = mu[bi, ai], s[bi, ai]
            loss = ((y - mu) ** 2 / (2 * s ** 2) + s).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            opt.step()
            tl += float(loss.detach())
        ev = run_eval(data["valid"])
        mae = float(np.mean([abs(p[2] - p[3]) for p in ev]))
        print(f"ep {ep} loss {tl:.1f} valid MAE {mae:.4f} t {time.time() - t0:.0f}s", flush=True)
        if mae < best:
            best = mae
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            torch.save(best_state, os.path.join(a.out, "model.pt"))
    model.load_state_dict(best_state)
    json.dump(vars(a) | {"best_valid_mae": best, "elements": ELEM, "max_atoms": MAXA},
              open(os.path.join(a.out, "config.json"), "w"), indent=1)
    for sp in ("valid", "test"):
        ev = run_eval(data[sp])
        with open(os.path.join(a.out, f"preds_{sp}.tsv"), "w") as f:
            f.write("rec_id\tatom\ty\tmu\tsigma\n")
            for p in ev:
                f.write("%s\t%d\t%.3f\t%.3f\t%.3f\n" % p)
        print(sp, "MAE", round(float(np.mean([abs(p[2] - p[3]) for p in ev])), 4), flush=True)


if __name__ == "__main__":
    main()
