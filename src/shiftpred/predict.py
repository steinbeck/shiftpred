"""Accurate-tier inference: heavy-atom graph (explicit H, caller ids) -> per-carbon shift + sigma.

    from shiftpred.predict import Predictor
    p = Predictor.load("path/to/model_dir_or_ensemble")
    out = p.predict(graph, solvent="CDCl3")   # {caller_id: {"shift", "sigma", "status"}}

An ensemble directory holds member subdirectories each with model.pt + config.json; the
prediction is the member mean, sigma combines the members' Student-t scales and their spread.
"""
from __future__ import annotations

import json
import os

import numpy as np

from .featurize import featurize_mol, solvent_onehot
from .graph import HeavyGraph


class Predictor:
    def __init__(self, models, configs, support=None, device="cpu"):
        self.models = models
        self.configs = configs
        self.support = support
        self.device = device

    @classmethod
    def load(cls, path: str, device: str = "cpu"):
        import torch

        from .model import ShiftMPNN

        dirs = [path] if os.path.exists(os.path.join(path, "model.pt")) else sorted(
            os.path.join(path, d) for d in os.listdir(path) if os.path.exists(os.path.join(path, d, "model.pt")))
        models, cfgs = [], []
        for d in dirs:
            cfg = json.load(open(os.path.join(d, "config.json")))
            m = ShiftMPNN(cfg.get("hidden", 256), cfg.get("layers", 5), use_solvent=not cfg.get("no_solvent", False))
            m.load_state_dict(torch.load(os.path.join(d, "model.pt"), map_location="cpu"))
            m.eval()
            m.to(device)
            models.append(m)
            cfgs.append(cfg)
        if not models:
            raise FileNotFoundError(f"no model.pt under {path}")
        sup = None
        sp = os.path.join(path, "support.spft")
        if os.path.exists(sp):
            from .support import Support

            sup = Support.load(sp)
        return cls(models, cfgs, sup, device)

    def _featurize(self, graph: HeavyGraph):
        mol, status = graph.to_rdkit()
        stereo = not self.configs[0].get("no_stereo", False)
        try:
            f = featurize_mol(mol, stereo=stereo)
        except Exception:  # noqa: BLE001
            f = featurize_mol(mol, stereo=False)
            status = status if status != "ok" else "stereo perception failed"
        return f, status

    def predict_many(self, graphs, solvents=None, batch: int = 128):
        """List of HeavyGraph -> list of dicts {caller_id: {...}} for carbons."""
        import torch

        solvents = solvents or [None] * len(graphs)
        feats = [self._featurize(g) for g in graphs]
        results = []
        with torch.no_grad():
            for s in range(0, len(graphs), batch):
                chunk = list(range(s, min(len(graphs), s + batch)))
                xs, eis, eas, svs, offs = [], [], [], [], []
                off = 0
                for k in chunk:
                    f = feats[k][0]
                    n = f["x"].shape[0]
                    xs.append(f["x"])
                    eis.append(f["edge_index"] + off)
                    eas.append(f["edge_attr"])
                    svs.append(np.repeat(solvent_onehot(solvents[k])[None, :], n, axis=0))
                    offs.append(off)
                    off += n
                dv = self.device
                x = torch.as_tensor(np.concatenate(xs), device=dv)
                ei = torch.as_tensor(np.concatenate(eis, axis=1), device=dv)
                ea = torch.as_tensor(np.concatenate(eas), device=dv)
                sv = torch.as_tensor(np.concatenate(svs), device=dv)
                mus, ss = [], []
                for m in self.models:
                    mu, ls = m(x, ei, ea, sv)
                    mus.append(mu.cpu().numpy())
                    ss.append(np.exp(ls.cpu().numpy()))
                mus, ss = np.stack(mus), np.stack(ss)
                mean = mus.mean(0)
                sigma = np.sqrt((ss ** 2).mean(0) + mus.var(0))
                for k, o in zip(chunk, offs):
                    g = graphs[k]
                    f, status = feats[k]
                    sup = self.support.radii(g) if self.support is not None else None
                    res = {}
                    for i in range(g.n):
                        if f["is_c"][i]:
                            st = status
                            if sup is not None and st == "ok":
                                st = "ok" if sup[i] >= 3 else ("low support" if sup[i] >= 0 else "unknown environment")
                            res[g.ids[i]] = {"shift": float(mean[o + i]), "sigma": float(sigma[o + i]),
                                             "status": st, "support": sup[i] if sup is not None else None}
                    results.append(res)
        return results

    def predict(self, graph: HeavyGraph, solvent: str | None = None):
        return self.predict_many([graph], [solvent])[0]
