"""shiftpred: 13C NMR shift prediction from heavy-atom graphs with explicit H counts.

    import shiftpred
    acc = shiftpred.load_accurate()   # accurate tier (needs torch + rdkit)
    fast = shiftpred.load_fast()      # fast tier (needs rdkit)
"""
from __future__ import annotations

import os

__version__ = "1.2.0"

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def load_accurate(path: str | None = None, device: str = "cpu"):
    """Accurate tier: distilled message-passing network with calibrated per-atom sigma."""
    from .predict import Predictor

    return Predictor.load(path or os.path.join(MODEL_DIR, "accurate"), device=device)


def load_fast(path: str | None = None):
    """Fast tier: integer environment keys and a table distilled from the accurate tier."""
    from .fast import FastPredictor, FastTable

    return FastPredictor(FastTable.load(path or os.path.join(MODEL_DIR, "fast", "table.spft")))


def scoring_params(path: str | None = None) -> dict:
    """Posterior parameters (kappa, nu, T, eps, norm) and per-class sigmas fitted on calibration decoys."""
    import json

    return json.load(open(path or os.path.join(MODEL_DIR, "accurate", "scoring.json")))
