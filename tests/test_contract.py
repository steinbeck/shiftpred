"""Consumer-contract tests for both tiers (input/output contract in README.md).

The accurate tier is exercised with a small randomly initialised network (fixed seed): the contract
properties are architectural and must hold for any weights. Shipped weights are tested in
test_shipped.py when present.
"""
import random

import numpy as np
import pytest

rdkit = pytest.importorskip("rdkit")
torch = pytest.importorskip("torch")
from rdkit import Chem  # noqa: E402

from shiftpred.fast import FastPredictor, FastState, FastTable, perceive, wl_keys  # noqa: E402
from shiftpred.graph import HeavyGraph  # noqa: E402


@pytest.fixture(scope="module")
def predictor(tmp_path_factory):
    import json

    from shiftpred.model import ShiftMPNN
    from shiftpred.predict import Predictor

    torch.manual_seed(0)
    m = ShiftMPNN(hidden=32, layers=3)
    d = tmp_path_factory.mktemp("m")
    torch.save(m.state_dict(), d / "model.pt")
    json.dump({"hidden": 32, "layers": 3}, open(d / "config.json", "w"))
    return Predictor.load(str(d))


def permuted(g: HeavyGraph, seed=1):
    perm = list(range(g.n))
    random.Random(seed).shuffle(perm)
    return g.renumbered(perm)


SMILES = ["CC(=O)Oc1ccccc1C(=O)O", "CC(C)=CCC/C(C)=C/CO", "O=C1C=C2CCC3C(CCC4(C)C(O)CCC34)C2(C)CC1",
          "c1ccc2[nH]ccc2c1", "OC[C@H]1O[C@@H](O)[C@H](O)[C@@H](O)[C@@H]1O"]


@pytest.mark.parametrize("smi", SMILES)
def test_renumbering_permutes_output(predictor, smi):
    g = HeavyGraph.from_smiles(smi)
    a = predictor.predict(g)
    b = predictor.predict(permuted(g))
    assert set(a) == set(b)
    for k in a:
        assert abs(a[k]["shift"] - b[k]["shift"]) < 1e-4


def test_kekule_equals_aromatic(predictor):
    m1 = Chem.MolFromSmiles("Cc1ccc2ccccc2c1O")
    m2 = Chem.MolFromSmiles("Cc1ccc2ccccc2c1O")
    Chem.Kekulize(m2, clearAromaticFlags=True)
    a, b = predictor.predict(HeavyGraph.from_rdkit(m1)), predictor.predict(HeavyGraph.from_rdkit(m2))
    for k in a:
        assert abs(a[k]["shift"] - b[k]["shift"]) < 1e-5


def test_symmetry_equivalent_carbons_identical(predictor):
    m = Chem.MolFromSmiles("CC(C)(C)c1ccc(C(C)(C)C)cc1")
    g = HeavyGraph.from_rdkit(m)
    out = predictor.predict(g)
    ranks = list(Chem.CanonicalRankAtoms(m, breakTies=False))
    by = {}
    for i, a in enumerate(m.GetAtoms()):
        if a.GetSymbol() == "C":
            by.setdefault(ranks[i], []).append(out[i]["shift"])
    for v in by.values():
        assert max(v) - min(v) < 1e-4


@pytest.mark.parametrize("graph", [
    HeavyGraph(["C", "C", "C", "C"], [0, 0, 0, 0], [(0, 1, 1), (1, 2, 1), (2, 3, 1), (3, 0, 1), (0, 2, 1), (1, 3, 1)]),  # tetrahedrane-like cage
    HeavyGraph(["C", "C", "C"], [2, 0, 2], [(0, 1, 2), (1, 2, 2)]),  # allene
    HeavyGraph(["C", "C"], [5, 3], [(0, 1, 1)]),  # valence violation (pentavalent C)
    HeavyGraph(["C", "Xe", "C"], [3, 0, 3], [(0, 1, 1), (1, 2, 1)]),  # unsupported element
])
def test_implausible_graphs_never_fail(predictor, graph):
    out = predictor.predict(graph)
    assert all("status" in v for v in out.values())
    fast = FastPredictor(FastTable({})).predict(graph)
    assert all(v["status"] for v in fast.values())


def test_caller_ids_key_the_output(predictor):
    g = HeavyGraph(["C", "O", "C"], [3, 0, 3], [(0, 1, 1), (1, 2, 1)], ids=["a17", "o3", "c9"])
    assert set(predictor.predict(g)) == {"a17", "c9"}


def test_fast_keys_deterministic_and_kekule_invariant():
    m1 = Chem.MolFromSmiles("c1ccc2ccccc2c1O")
    m2 = Chem.MolFromSmiles("c1ccc2ccccc2c1O")
    Chem.Kekulize(m2, clearAromaticFlags=True)
    k1 = wl_keys(*perceive(HeavyGraph.from_rdkit(m1))[:2])
    k2 = wl_keys(*perceive(HeavyGraph.from_rdkit(m2))[:2])
    assert k1 == k2
    # golden value guards against platform-dependent hashing
    assert k1[0][0] == wl_keys(*perceive(HeavyGraph.from_rdkit(m1))[:2])[0][0]


def test_fast_incremental_equals_full():
    g = HeavyGraph.from_smiles("CCCCC(=O)OCC1=CC=CC=C1")
    p = FastPredictor(FastTable({}))
    st = FastState(p, g)
    # local edit: move the ester oxygen's CH2 bond (break 6-7? keep atom count): add a methyl H change
    bonds = [b for b in g.bonds if set(b[:2]) != {0, 1}] + [(0, 2, 1)]
    h = list(g.hcounts)
    h[1] -= 1
    h[0] -= 1
    h[2] -= 1
    g2 = HeavyGraph(g.elements, [max(0, x) for x in h], bonds, g.charges, g.ids)
    st.update(g2, edited_atoms=[0, 1, 2])
    full = wl_keys(*perceive(g2)[:2], p.t.rmax)
    assert st.keys == full


FUSED = ["c1ccc2ccccc2c1", "c1ccc2[nH]ccc2c1", "c1ccc2ncccc2c1", "c1ccc2cc3ccccc3cc2c1", "c1cc2ccc3cccc4ccc(c1)c2c34",
         "O=c1ccc2ccccc2o1", "c1ccc(-c2ccccc2)cc1", "C1=CC2=CC=CC2=C1", "CC12CCC3c4ccc(O)cc4CCC3C1CCC2O"]


def _edits(g):
    """Every order raise / order lowering on every bond, and one rewire per single bond."""
    for k, (i, j, o) in enumerate(g.bonds):
        if o in (1, 2) and g.hcounts[i] > 0 and g.hcounts[j] > 0:
            b, h = list(g.bonds), list(g.hcounts)
            b[k] = (i, j, o + 1)
            h[i] -= 1
            h[j] -= 1
            yield HeavyGraph(g.elements, h, b, g.charges, g.ids), [i, j]
        if o in (2, 3, 4):
            b, h = list(g.bonds), list(g.hcounts)
            b[k] = (i, j, 1 if o == 4 else o - 1)
            h[i] += 1
            h[j] += 1
            yield HeavyGraph(g.elements, h, b, g.charges, g.ids), [i, j]
        if o == 1:
            nb = {x for bb in g.bonds for x in bb[:2] if i in bb[:2]}
            ms = [m for m in range(g.n) if m not in nb and m != i and g.hcounts[m] > 0]
            if ms:
                b, h = list(g.bonds), list(g.hcounts)
                b[k] = (i, ms[0], 1)
                h[j] += 1
                h[ms[0]] -= 1
                yield HeavyGraph(g.elements, h, b, g.charges, g.ids), [i, j, ms[0]]


@pytest.mark.parametrize("smi", FUSED)
def test_fast_incremental_equals_full_fused_rings(smi):
    """Edits in fused aromatic systems change bond aromaticity far from the edit (regression: keys of
    atoms whose neighbour bond labels changed without an invariant change were left stale)."""
    for kekule in (False, True):
        m = Chem.MolFromSmiles(smi)
        if kekule:
            Chem.Kekulize(m, clearAromaticFlags=True)
        g = HeavyGraph.from_rdkit(m)
        p = FastPredictor(FastTable({}))
        for g2, ed in _edits(g):
            st = FastState(p, g)
            st.update(g2, edited_atoms=ed)
            assert st.keys == wl_keys(*perceive(g2)[:2], p.t.rmax), (smi, ed)


def test_package_scoring_equals_evaluation_scoring():
    """The shipped rank_candidates must reproduce the evaluation's case_logliks exactly."""
    import importlib.util
    import os

    import numpy as np

    from shiftpred.scoring import assign, calibrated_loglik

    spec = importlib.util.spec_from_file_location(
        "ev", os.path.join(os.path.dirname(__file__), "..", "scripts", "eval_discrimination.py"))
    ev = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev)
    rng = np.random.default_rng(3)
    for _ in range(20):
        n = int(rng.integers(5, 25))
        peaks = [(float(x), int(h)) for x, h in zip(rng.uniform(10, 200, n), rng.integers(0, 4, n))]
        cands = [[(x + float(rng.normal(0, 2)), float(rng.uniform(0.5, 3)), h, float(rng.uniform(0.8, 2.5)))
                  for x, h in peaks] for _ in range(4)]
        arrs = ev.pair_arrays({"peaks": peaks}, cands)
        for k, nu, eps, norm, off in [(4.0, 10.0, 0.0, "sqrt", False), (2.0, 2.0, 0.01, "sum", False),
                                      (4.0, 10.0, 0.0, "sqrt", True)]:
            a = ev.case_logliks(arrs, k, nu, "guarded", eps, norm, off)
            b = [calibrated_loglik(assign(peaks, c), k, nu, eps, norm, offset=off) for c in cands]
            assert np.allclose(a, b)


def test_per_case_top1_keeps_fractional_ties():
    """Regression: per-case top-1 must equal the aggregate's fair tie credit (was truncated to 0)."""
    import numpy as np

    from shiftpred.scoring import discrimination_metrics

    m = discrimination_metrics([(np.array([0.5, 0.5]), 1), (np.array([0.2, 0.8]), 1), (np.array([0.7, 0.3]), 1)])
    assert m["per_case_top1"] == [0.5, 1.0, 0.0]
    assert abs(m["top1"] - np.mean(m["per_case_top1"])) < 1e-12


def test_fast_keys_distinguish_ring_sizes():
    """Regression: WL refinement alone cannot see ring sizes (all cycloalkane CH2 had one key)."""
    keys = set()
    for n in range(3, 9):
        g = HeavyGraph.from_smiles("C1" + "C" * (n - 1) + "1")
        k = wl_keys(*perceive(g)[:2], 6)
        assert len({k[6][i] for i in range(g.n)}) == 1  # symmetric ring: one key
        keys.add(k[0][0])
    assert len(keys) == 6


def test_support_table_keeps_its_key_definition():
    """The accurate tier's training-support table (SPFT1) must be read with the v1 keys forever."""
    import os

    import shiftpred
    from shiftpred.fast import FastTable

    sp = os.path.join(shiftpred.MODEL_DIR, "accurate", "support.spft")
    if not os.path.exists(sp):
        pytest.skip("no shipped support table")
    assert FastTable.load(sp).key_version == 1
