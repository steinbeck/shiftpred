"""Tests against the shipped models (skipped when the package has no models, e.g. in a source checkout
before `scripts/package_models.sh`)."""
import os

import pytest

import shiftpred

pytest.importorskip("rdkit")
HAVE_ACC = os.path.exists(os.path.join(shiftpred.MODEL_DIR, "accurate"))
HAVE_FAST = os.path.exists(os.path.join(shiftpred.MODEL_DIR, "fast", "table.spft"))


@pytest.mark.skipif(not HAVE_ACC, reason="no shipped accurate model")
def test_accurate_sane_values():
    pytest.importorskip("torch")
    from shiftpred.graph import HeavyGraph

    p = shiftpred.load_accurate()
    out = p.predict(HeavyGraph.from_smiles("CC(=O)OCC"), solvent="CDCl3")  # ethyl acetate
    shifts = sorted(v["shift"] for v in out.values())
    ref = [14.2, 21.0, 60.4, 171.1]  # literature, CDCl3
    assert all(abs(a - b) < 3.0 for a, b in zip(shifts, ref))
    assert all(v["sigma"] > 0 for v in out.values())
    assert all(v["status"] in ("ok", "low support", "unknown environment") for v in out.values())


@pytest.mark.skipif(not HAVE_FAST, reason="no shipped fast table")
def test_fast_sane_values_and_integer_output():
    from shiftpred.graph import HeavyGraph

    fp = shiftpred.load_fast()
    out = fp.predict(HeavyGraph.from_smiles("CC(=O)OCC"))
    assert all(isinstance(v["shift_cppm"], int) for v in out.values())
    shifts = sorted(v["shift_cppm"] / 100 for v in out.values())
    ref = [14.2, 21.0, 60.4, 171.1]
    assert all(abs(a - b) < 4.0 for a, b in zip(shifts, ref))


@pytest.mark.skipif(not HAVE_ACC, reason="no shipped accurate model")
def test_scoring_params_present():
    sp = shiftpred.scoring_params()
    assert {"kappa", "nu", "T", "eps", "norm", "class_sigma"} <= set(sp)
