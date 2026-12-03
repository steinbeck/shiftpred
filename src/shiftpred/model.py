"""Local message-passing network for per-carbon 13C shifts (accurate tier).

Edge-conditioned message passing (D-MPNN-like on atoms) with L layers and no global readout or
attention, so a carbon's prediction depends only on atoms within L bonds (plus the solvent
input) — the property the fast tier and incremental re-scoring rely on.
Head: Student-t location/scale per atom (nu fixed) or plain L1.
"""
from __future__ import annotations

import torch
from torch import nn

from .featurize import N_ATOM_FEAT, N_BOND_FEAT, SOLVENTS


class MPLayer(nn.Module):
    def __init__(self, h: int, e: int):
        super().__init__()
        self.msg = nn.Sequential(nn.Linear(2 * h + e, h), nn.SiLU(), nn.Linear(h, h))
        self.upd = nn.Sequential(nn.Linear(2 * h, h), nn.SiLU(), nn.Linear(h, h))
        self.norm = nn.LayerNorm(h)

    def forward(self, hx, edge_index, eattr):
        src, dst = edge_index
        m = self.msg(torch.cat([hx[src], hx[dst], eattr], dim=-1))
        agg = torch.zeros_like(hx).index_add_(0, dst, m)
        return self.norm(hx + self.upd(torch.cat([hx, agg], dim=-1)))


class ShiftMPNN(nn.Module):
    def __init__(self, hidden: int = 256, layers: int = 5, use_solvent: bool = True, dropout: float = 0.0):
        super().__init__()
        self.use_solvent = use_solvent
        self.inp = nn.Linear(N_ATOM_FEAT + (len(SOLVENTS) if use_solvent else 0), hidden)
        self.einp = nn.Linear(N_BOND_FEAT, hidden // 4)
        self.layers = nn.ModuleList([MPLayer(hidden, hidden // 4) for _ in range(layers)])
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Dropout(dropout),
                                  nn.Linear(hidden, 2))
        self.register_buffer("y_mean", torch.tensor(100.0))
        self.register_buffer("y_std", torch.tensor(50.0))

    def forward(self, x, edge_index, eattr, solv=None):
        if self.use_solvent:
            x = torch.cat([x, solv], dim=-1)
        h = self.inp(x)
        e = self.einp(eattr)
        for lay in self.layers:
            h = lay(h, edge_index, e)
        out = self.head(h)
        mu = out[:, 0] * self.y_std + self.y_mean
        log_s = out[:, 1].clamp(-6, 4)
        return mu, log_s


def student_t_nll(y, mu, log_s, nu: float = 4.0):
    s = torch.exp(log_s)
    z = (y - mu) / s
    return (log_s + 0.5 * (nu + 1) * torch.log1p(z * z / nu)).mean()
