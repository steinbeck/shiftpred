#!/usr/bin/env python3
"""Byte-identity of the fast tier: predict a fixed set of graphs and print the sha256 of the canonical
output (JSON with sorted keys, integers only). Run in two processes and on each platform; the hashes
must match.

  fast_determinism.py --write-graphs SMILES_FILE OUT.graphs.jsonl [N]   # once, on one machine
  fast_determinism.py TABLE.spft GRAPHS.graphs.jsonl                    # on every platform

The graph file holds explicit heavy-atom graphs (Kekulé bond orders, explicit H counts), so the
comparison does not depend on how a given RDKit version parses SMILES; RDKit is then used only
inside the fast tier, as in production. A plain SMILES file is still accepted as input.
"""
import hashlib
import json
import os
import platform
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
from rdkit import Chem, RDLogger  # noqa: E402

RDLogger.DisableLog("rdApp.*")
from shiftpred.fast import FastPredictor, FastTable  # noqa: E402
from shiftpred.graph import HeavyGraph  # noqa: E402


def write_graphs(smi_file, out, n):
    k = 0
    with open(out, "w") as fh:
        for s in [l.split()[0] for l in open(smi_file) if l.strip()]:
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            Chem.Kekulize(m, clearAromaticFlags=True)
            g = HeavyGraph.from_rdkit(m)
            fh.write(json.dumps({"id": k, "elements": g.elements, "hcounts": g.hcounts,
                                 "bonds": [list(b) for b in g.bonds], "charges": g.charges}) + "\n")
            k += 1
            if k >= n:
                break
    print("graphs", k)


def load_graphs(path):
    if path.endswith(".graphs.jsonl"):
        for line in open(path):
            d = json.loads(line)
            yield d["id"], HeavyGraph(d["elements"], d["hcounts"], [tuple(b) for b in d["bonds"]],
                                      charges=d.get("charges") or [0] * len(d["elements"]))
    else:
        for k, s in enumerate(l.split()[0] for l in open(path) if l.strip()):
            m = Chem.MolFromSmiles(s)
            if m is not None:
                yield k, HeavyGraph.from_rdkit(m)


def main():
    if sys.argv[1] == "--write-graphs":
        write_graphs(sys.argv[2], sys.argv[3], int(sys.argv[4]) if len(sys.argv) > 4 else 2000)
        return
    table, src = sys.argv[1], sys.argv[2]
    fp = FastPredictor(FastTable.load(table))
    out = []
    for k, g in load_graphs(src):
        r = fp.predict(g)
        out.append([k, sorted((int(i), v["shift_cppm"], v["sigma_cppm"], v["radius"], v["status"])
                              for i, v in r.items())])
    blob = json.dumps(out, sort_keys=True, separators=(",", ":")).encode()
    print(platform.system(), platform.machine(), "python", platform.python_version(), "n", len(out),
          "table_sha256", hashlib.sha256(open(table, "rb").read()).hexdigest()[:16],
          "output_sha256", hashlib.sha256(blob).hexdigest())


if __name__ == "__main__":
    main()
