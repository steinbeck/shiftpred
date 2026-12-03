#!/usr/bin/env python3
"""Per-carbon predictions of the JK19 reimplementation for gold atoms or candidate sets (GPU, Draco).

  predict_jk19.py MODEL_DIR cases.jsonl OUT.jsonl      # discrimination cases: candidates per case
  predict_jk19.py MODEL_DIR --smiles SMILES.txt OUT.jsonl   # one SMILES per line
Output JSONL: {"case": ..., "preds": [[[atom_idx, mu, sigma], ...] per candidate]} (atom indices of the
RDKit molecule parsed from the candidate SMILES; heavy atoms keep their indices under AddHs).
"""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_jk19 import JK19, prep, batchify  # noqa: E402
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
mdir = sys.argv[1]
cfg = json.load(open(os.path.join(mdir, "config.json")))
dev = "cuda" if torch.cuda.is_available() else "cpu"
model = None


def predict(smiles_list):
    global model
    items, keep = [], []
    for k, s in enumerate(smiles_list):
        p = prep(s)
        m = Chem.MolFromSmiles(s)
        if p is None or m is None:
            continue
        cs = np.array([a.GetIdx() for a in m.GetAtoms() if a.GetSymbol() == "C"])
        items.append({"X": p[0], "G": p[1], "atoms": cs, "y": np.zeros(len(cs), np.float32)})
        keep.append(k)
    if model is None:
        model = JK19(items[0]["X"].shape[1], cfg["width"], cfg["layers"]).to(dev)
        model.load_state_dict(torch.load(os.path.join(mdir, "model.pt"), map_location=dev))
        model.eval()
    out = [None] * len(smiles_list)
    with torch.no_grad():
        for i in range(0, len(items), 64):
            ch = items[i:i + 64]
            X, G, msk, bi, ai, _ = batchify(ch, dev)
            mu, s = model(X, G, msk)
            mu, s = mu[bi, ai].cpu().numpy(), s[bi, ai].cpu().numpy()
            pos = 0
            for j, it in enumerate(ch):
                n = len(it["atoms"])
                out[keep[i + j]] = [[int(a), float(mu[pos + t]), float(s[pos + t])] for t, a in enumerate(it["atoms"])]
                pos += n
    return out


if sys.argv[2] == "--smiles":
    smis = [l.strip() for l in open(sys.argv[3]) if l.strip()]
    with open(sys.argv[4], "w") as f:
        for s, p in zip(smis, predict(smis)):
            f.write(json.dumps({"smiles": s, "preds": p}) + "\n")
else:
    with open(sys.argv[3], "w") as f:
        for line in open(sys.argv[2]):
            c = json.loads(line)
            f.write(json.dumps({"case": c["case"], "preds": predict(c["candidates"])}) + "\n")
