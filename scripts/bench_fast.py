#!/usr/bin/env python3
"""Time the fast tier per structure on one core: perceive + keys (+ lookup if a table is given).
  bench_fast.py SMILES_FILE [TABLE.spft] [RMAX]   -> prints ms/structure for 13-32 C structures"""
import sys, time, os
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
os.environ.setdefault("OMP_NUM_THREADS", "1")
from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")
from shiftpred.graph import HeavyGraph
from shiftpred.fast import perceive, wl_keys, FastTable, FastPredictor
smis = [l.split()[0] for l in open(sys.argv[1]) if l.strip()]
rmax = int(sys.argv[3]) if len(sys.argv) > 3 else 6
graphs = []
for s in smis:
    m = Chem.MolFromSmiles(s)
    if m is not None and 13 <= sum(a.GetSymbol() == "C" for a in m.GetAtoms()) <= 32:
        graphs.append(HeavyGraph.from_rdkit(m))
graphs = graphs[:500]
t = time.perf_counter()
for g in graphs:
    perceive(g)
tp = (time.perf_counter() - t) / len(graphs) * 1000
pre = [perceive(g) for g in graphs]
t = time.perf_counter()
for inv, nb, st, isc in pre:
    wl_keys(inv, nb, rmax)
tk = (time.perf_counter() - t) / len(graphs) * 1000
line = f"n={len(graphs)} rmax={rmax} perceive {tp:.3f} ms, keys {tk:.3f} ms"
if len(sys.argv) > 2 and sys.argv[2] != "-":
    fp = FastPredictor(FastTable.load(sys.argv[2]))
    t = time.perf_counter()
    for g in graphs:
        fp.predict(g)
    line += f", full predict {(time.perf_counter() - t) / len(graphs) * 1000:.3f} ms"
print(line)

# ---- incremental re-prediction after local edits (the move types of faulon-ng's annealing)
from shiftpred.fast import FastState  # noqa: E402


def edits(g):
    """Yield (name, new_graph, edited_atoms) for one deterministic edit of each type."""
    B = list(g.bonds)
    H = list(g.hcounts)
    raise_ = [(k, i, j) for k, (i, j, o) in enumerate(B) if o in (1, 2) and H[i] > 0 and H[j] > 0]
    if raise_:
        k, i, j = raise_[len(raise_) // 2]
        b, h = list(B), list(H)
        b[k] = (i, j, B[k][2] + 1)
        h[i] -= 1
        h[j] -= 1
        yield "raise order", HeavyGraph(g.elements, h, b, g.charges, g.ids), [i, j]
    lower = [(k, i, j) for k, (i, j, o) in enumerate(B) if o in (2, 3, 4)]
    if lower:
        k, i, j = lower[len(lower) // 2]
        b, h = list(B), list(H)
        o = B[k][2]
        b[k] = (i, j, 1 if o == 4 else o - 1)
        h[i] += 1
        h[j] += 1
        yield "lower order", HeavyGraph(g.elements, h, b, g.charges, g.ids), [i, j]
    # rewire: break single bond (i, j), bond i to a carbon m that has an H (j gains one H, m loses one)
    singles = [(k, i, j) for k, (i, j, o) in enumerate(B) if o == 1]
    for k, i, j in singles[len(singles) // 3:]:
        nb = {x for b in B for x in b[:2] if i in b[:2]}
        ms = [m for m in range(g.n) if m not in nb and m != i and g.elements[m] == "C" and H[m] > 0]
        if ms:
            m = ms[len(ms) // 2]
            b, h = list(B), list(H)
            b[k] = (i, m, 1)
            h[j] += 1
            h[m] -= 1
            yield "rewire", HeavyGraph(g.elements, h, b, g.charges, g.ids), [i, j, m]
            break


if len(sys.argv) > 2 and sys.argv[2] != "-":
    times, res = [], {}
    for g in graphs:
        st = FastState(fp, g)
        for name, g2, ed in edits(g):
            t = time.perf_counter()
            out2 = st.update(g2, ed)
            times.append(time.perf_counter() - t)
            full = fp.predict(g2)
            ok, n = res.get(name, (0, 0))
            res[name] = (ok + (out2 == full), n + 1)
            st = FastState(fp, g)  # reset for the next edit type
    print(f"incremental update {np.mean(times) * 1000:.3f} ms (n={len(times)}); equal to full prediction: "
          + ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in res.items()))
