#!/usr/bin/env python3
"""Accurate-tier CPU throughput: batched prediction (featurisation included) on 13-32 C structures.
  bench_accurate.py MODEL_DIR SMILES_FILE [THREADS=4] [N=1000]"""
import os, sys, time
threads = int(sys.argv[3]) if len(sys.argv) > 3 else 4
os.environ["OMP_NUM_THREADS"] = str(threads)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import torch
torch.set_num_threads(threads)
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
from shiftpred.graph import HeavyGraph
from shiftpred.predict import Predictor
n = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
gs = []
for s in open(sys.argv[2]):
    m = Chem.MolFromSmiles(s.split()[0])
    if m is not None and 13 <= sum(a.GetSymbol() == "C" for a in m.GetAtoms()) <= 32:
        gs.append(HeavyGraph.from_rdkit(m))
    if len(gs) >= n:
        break
p = Predictor.load(sys.argv[1])
p.predict_many(gs[:50])
t = time.perf_counter()
p.predict_many(gs, batch=256)
dt = (time.perf_counter() - t) / len(gs) * 1000
print(f"n={len(gs)} members={len(p.models)} threads={threads} -> {dt:.2f} ms/structure (incl. featurisation, support, CPU)")
