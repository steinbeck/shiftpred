"""Training support of a carbon environment (largest fast-key radius seen >= 2 times in training)."""
from __future__ import annotations

from .fast import FastTable, perceive, wl_keys


class Support:
    def __init__(self, table: FastTable, min_count: int = 2):
        self.t = table
        self.min_count = min_count

    @classmethod
    def load(cls, path: str):
        return cls(FastTable.load(path))

    def radii(self, graph) -> list[int]:
        inv, nbrs, status, is_c = perceive(graph, self.t.key_version)  # the table's own key definition
        keys = wl_keys(inv, nbrs, self.t.rmax)
        out = []
        for i in range(graph.n):
            r_best = -1
            for r in range(self.t.rmax + 1):
                e = self.t.entries.get((r, keys[r][i]))
                if e is None or e[2] < self.min_count:
                    break
                r_best = r
            out.append(r_best)
        return out


def support_bin(r: int) -> str:
    return "lo" if r <= 2 else ("mid" if r <= 4 else "hi")


def mondrian_key(carbon_cls: str, r: int | None) -> str:
    return carbon_cls if r is None else f"{carbon_cls}|{support_bin(r)}"
