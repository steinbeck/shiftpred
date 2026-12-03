"""Fast tier: integer environment keys + distilled lookup table (deterministic, incremental).

Keys. Each heavy atom gets an integer invariant from (element, explicit H count, heavy degree,
formal charge, aromatic flag, ring flag, smallest ring size 3..8); bonds are labelled (1, 2, 3, aromatic). Weisfeiler-Lehman
refinement with a fixed 64-bit mixing function (splitmix64) over the SORTED multiset of
(bond label, neighbour key) gives key_r for r = 0..R. Only Python integers are involved, so keys
are identical on every platform and in every process (no use of Python's salted hash()).

Table. key_r -> (shift in 0.01 ppm as int, sigma in 0.01 ppm as int, count), built by running the
accurate tier over a structure corpus (fast_build.py) and averaging teacher predictions per key.
Prediction: largest r with an entry of count >= min_count; status 'ok' for r >= 3, 'low support'
for r in (1, 2), 'unknown environment' if nothing matches (class default used).

Incremental: after a local edit only atoms within R bonds of the edited atoms change keys;
FastState keeps per-atom keys and recomputes that neighbourhood only.
Aromaticity comes from RDKit perception on the heavy graph (Kekulé/aromatic inputs coincide).
"""
from __future__ import annotations

import struct
from hashlib import blake2b

MASK = (1 << 64) - 1
# Table format = key definition. SPFT1: invariant without ring size (the accurate tier's frozen
# training-support table uses it); SPFT2: smallest ring size added (fast-tier table from 2026-11-12).
# A table is always read with the key definition it was written with.
MAGIC = {1: b"SPFT1\0", 2: b"SPFT2\0"}
KEY_VERSION = 2
R_MAX = 5
ELEM_CODE = {"C": 6, "N": 7, "O": 8, "S": 16, "P": 15, "F": 9, "Cl": 17, "Br": 35, "I": 53, "Si": 14, "B": 5, "Se": 34}


def splitmix(x: int) -> int:
    x = (x + 0x9E3779B97F4A7C15) & MASK
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & MASK
    return x ^ (x >> 31)


def mix_seq(seq) -> int:
    h = 0x84222325CBF29CE4
    for v in seq:
        h = splitmix(h ^ (v & MASK))
    return h


_ATOM_CACHE = {}


def _ring_bonds(n, bonds):
    """Set of bond indices that lie in a ring (non-bridges), Tarjan's algorithm, iterative."""
    adj = [[] for _ in range(n)]
    for k, (i, j, _) in enumerate(bonds):
        adj[i].append((j, k))
        adj[j].append((i, k))
    disc, low = [-1] * n, [0] * n
    bridges = set()
    t = 0
    for root in range(n):
        if disc[root] != -1:
            continue
        stack = [(root, -1, iter(adj[root]))]
        disc[root] = low[root] = t
        t += 1
        while stack:
            v, pe, it = stack[-1]
            for w, k in it:
                if k == pe:
                    continue
                if disc[w] == -1:
                    disc[w] = low[w] = t
                    t += 1
                    stack.append((w, k, iter(adj[w])))
                    break
                low[v] = min(low[v], disc[w])
            else:
                stack.pop()
                if stack:
                    u = stack[-1][0]
                    low[u] = min(low[u], low[v])
                    if low[v] > disc[u]:
                        bridges.add(pe)
    return {k for k in range(len(bonds)) if k not in bridges}


RING_CAP = 8  # smallest ring sizes >= 8 share one label


def _smallest_rings(n, bonds, ring_bonds):
    """Smallest ring size through each atom (0 = acyclic, sizes >= RING_CAP -> RING_CAP).

    Weisfeiler-Lehman refinement only sees the tree of walks from an atom and cannot tell where two
    walks meet again, so it cannot tell ring sizes apart (cyclopropane and cyclohexane CH2 get the
    same keys at every radius). The smallest ring size therefore enters the atom invariant. Per ring
    atom v: breadth-first search over ring bonds to depth RING_CAP // 2, each node tagged with the
    neighbour of v it was reached through; the first edge joining two different tags (or a tag back
    to v) closes the shortest cycle through v."""
    adj = [[] for _ in range(n)]
    for k in ring_bonds:
        i, j, _ = bonds[k]
        adj[i].append(j)
        adj[j].append(i)
    size = [0] * n
    dist = [-1] * n
    tag = [-1] * n
    for v in range(n):
        av = adj[v]
        if not av:
            continue
        best = RING_CAP
        dist[v] = 0
        touched = [v]
        for u in av:
            dist[u] = 1
            tag[u] = u
            touched.append(u)
        frontier = av
        d = 1
        while frontier and 2 * d + 1 < best:  # a cycle closed at depth d has length >= 2d + 1
            nxt = []
            for x in frontier:
                tx = tag[x]
                for y in adj[x]:
                    dy = dist[y]
                    if dy == -1:
                        dist[y] = d + 1
                        tag[y] = tx
                        nxt.append(y)
                        touched.append(y)
                    elif dy > 0 and tag[y] != tx and d + dy + 1 < best:
                        best = d + dy + 1
            frontier = nxt
            d += 1
        for t in touched:
            dist[t] = -1
        size[v] = best
    return size


def _needs_aromaticity(graph, ring_bonds):
    """Aromaticity can only arise in rings with double/aromatic bonds."""
    return any(graph.bonds[k][2] in (2, 4) for k in ring_bonds)


def _aromatic_flags(graph):
    """(atom aromatic flags, bond aromatic flags) from RDKit perception on the heavy graph."""
    from rdkit import Chem

    rw = Chem.RWMol()
    for el, h, q in zip(graph.elements, graph.hcounts, graph.charges):
        key = (el, int(h), int(q))
        at = _ATOM_CACHE.get(key)
        if at is None:
            at = Chem.Atom(el)
            at.SetNumExplicitHs(int(h))
            at.SetNoImplicit(True)
            at.SetFormalCharge(int(q))
            _ATOM_CACHE[key] = at
        rw.AddAtom(at)
    for i, j, o in graph.bonds:
        if o == 4:
            rw.AddBond(int(i), int(j), Chem.BondType.AROMATIC)
            rw.GetBondBetweenAtoms(int(i), int(j)).SetIsAromatic(True)
            rw.GetAtomWithIdx(int(i)).SetIsAromatic(True)
            rw.GetAtomWithIdx(int(j)).SetIsAromatic(True)
        else:
            rw.AddBond(int(i), int(j), _BT[o])
    mol = rw.GetMol()
    try:
        Chem.SanitizeMol(mol, Chem.SanitizeFlags.SANITIZE_KEKULIZE | Chem.SanitizeFlags.SANITIZE_SETAROMATICITY
                         | Chem.SanitizeFlags.SANITIZE_SYMMRINGS | Chem.SanitizeFlags.SANITIZE_PROPERTIES)
        status = "ok"
    except Exception as exc:  # noqa: BLE001
        status = "valence violation: " + str(exc).split("\n")[0][:60]
        mol = rw.GetMol()
        mol.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(mol)
    aro = [a.GetIsAromatic() for a in mol.GetAtoms()]
    baro = {}
    for b in mol.GetBonds():
        baro[(b.GetBeginAtomIdx(), b.GetEndAtomIdx())] = b.GetIsAromatic()
    return aro, baro, status


_BT = {}


def perceive(graph, key_version: int = KEY_VERSION):
    """Return (atom_inv, nbrs, status, is_c) with nbrs[i] = list of (bond_label, j).

    Degree, H count, charge and ring membership come straight from the graph; RDKit is only asked
    for aromaticity, and only when a ring carries a double or aromatic bond."""
    from rdkit import Chem

    if not _BT:
        _BT.update({1: Chem.BondType.SINGLE, 2: Chem.BondType.DOUBLE, 3: Chem.BondType.TRIPLE})
    n = graph.n
    rb = _ring_bonds(n, graph.bonds)
    in_ring = [False] * n
    for k in rb:
        i, j, _ = graph.bonds[k]
        in_ring[i] = in_ring[j] = True
    status = "ok"
    aro = [False] * n
    baro = {}
    if _needs_aromaticity(graph, rb):
        aro, baro, status = _aromatic_flags(graph)
    deg = [0] * n
    nbrs = [[] for _ in range(n)]
    valence = [0] * n
    for i, j, o in graph.bonds:
        deg[i] += 1
        deg[j] += 1
        a = baro.get((i, j), baro.get((j, i), o == 4))
        lab = 4 if a else int(o)
        nbrs[i].append((lab, j))
        nbrs[j].append((lab, i))
        valence[i] += 1.5 if o == 4 else o
        valence[j] += 1.5 if o == 4 else o
    if key_version >= 2:
        ring = _smallest_rings(n, graph.bonds, rb)
        inv = [_h((ELEM_CODE.get(el, 200), int(h), deg[k], int(q) + 8, int(aro[k]), int(in_ring[k]), ring[k]))
               for k, (el, h, q) in enumerate(zip(graph.elements, graph.hcounts, graph.charges))]
    else:
        inv = [_h((ELEM_CODE.get(el, 200), int(h), deg[k], int(q) + 8, int(aro[k]), int(in_ring[k])))
               for k, (el, h, q) in enumerate(zip(graph.elements, graph.hcounts, graph.charges))]
    if status == "ok":
        for k, el in enumerate(graph.elements):
            if el == "C" and valence[k] + graph.hcounts[k] > 4.5:
                status = "valence violation"
                break
    return inv, nbrs, status, [el == "C" for el in graph.elements]


def _h(values) -> int:
    """64-bit key of an integer sequence: blake2b over little-endian uint64 (C speed, portable)."""
    return int.from_bytes(blake2b(struct.pack("<%dQ" % len(values), *values), digest_size=8).digest(), "little")


def wl_keys(inv, nbrs, rmax: int = R_MAX):
    """keys[r][i] for r = 0..rmax (Weisfeiler-Lehman refinement with sorted neighbour multisets)."""
    keys = [list(inv)]
    for r in range(1, rmax + 1):
        prev = keys[-1]
        cur = []
        for i in range(len(inv)):
            ms = sorted(((prev[j] + lab * 0x9E3779B97F4A7C15) & MASK) for lab, j in nbrs[i])
            cur.append(_h([r, prev[i], *ms]))
        keys.append(cur)
    return keys


class FastTable:
    def __init__(self, entries=None, rmax: int = R_MAX, min_count: int = 1, default=None,
                 key_version: int = KEY_VERSION):
        self.entries = entries or {}  # (r, key) -> (shift_cppm, sigma_cppm, count)
        self.rmax = rmax
        self.key_version = key_version
        self.min_count = min_count
        self.default = default or {}

    def lookup(self, keys, i):
        for r in range(self.rmax, -1, -1):
            e = self.entries.get((r, keys[r][i]))
            if e is not None and e[2] >= self.min_count:
                return e, r
        return None, -1

    # ---- binary serialisation (portable: little-endian fixed-width records, sorted keys)
    def save(self, path):
        items = sorted(self.entries.items())
        with open(path, "wb") as f:
            f.write(MAGIC[self.key_version])
            f.write(struct.pack("<II", self.rmax, len(items)))
            for (r, k), (s, sg, c) in items:
                f.write(struct.pack("<BQiII", r, k, s, sg, min(c, 2**32 - 1)))

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            magic = f.read(6)
            version = {v: k for k, v in MAGIC.items()}.get(magic)
            if version is None:
                raise ValueError(f"fast table {path} has unknown format {magic!r}")
            rmax, n = struct.unpack("<II", f.read(8))
            rec = struct.Struct("<BQiII")
            data = f.read(rec.size * n)
        ent = {}
        for off in range(0, len(data), rec.size):
            r, k, s, sg, c = rec.unpack_from(data, off)
            ent[(r, k)] = (s, sg, c)
        return cls(ent, rmax, key_version=version)


class FastPredictor:
    def __init__(self, table: FastTable):
        self.t = table

    def predict(self, graph):
        inv, nbrs, status, is_c = perceive(graph, self.t.key_version)
        keys = wl_keys(inv, nbrs, self.t.rmax)
        return self._emit(graph, keys, is_c, status)

    def _emit(self, graph, keys, is_c, status):
        out = {}
        for i in range(len(is_c)):
            if not is_c[i]:
                continue
            e, r = self.t.lookup(keys, i)
            if e is None:
                out[graph.ids[i]] = {"shift_cppm": 12800, "sigma_cppm": 5000, "radius": -1,
                                     "status": "unknown environment"}
            else:
                st = "ok" if r >= 3 else "low support"
                if status != "ok":
                    st = status
                out[graph.ids[i]] = {"shift_cppm": e[0], "sigma_cppm": e[1], "radius": r, "status": st}
        return out


class FastState:
    """Incremental re-prediction: keep keys, recompute only atoms within rmax bonds of an edit."""

    def __init__(self, predictor: FastPredictor, graph):
        self.p = predictor
        self.graph = graph
        self.inv, self.nbrs, self.status, self.is_c = perceive(graph, predictor.t.key_version)
        self.keys = wl_keys(self.inv, self.nbrs, predictor.t.rmax)

    def update(self, new_graph, edited_atoms):
        """new_graph must keep atom positions; edited_atoms = positions whose bonds/H changed."""
        inv, nbrs, status, is_c = perceive(new_graph, self.p.t.key_version)
        rmax = self.p.t.rmax
        # seeds: the edited atoms plus every atom whose invariant or labelled neighbour list changed
        # (an edit can change aromaticity, and with it bond labels, far along a ring system without
        # changing the invariants of the bond's atoms)
        seed = set(edited_atoms)
        n_old = len(self.inv)
        for i in range(len(inv)):
            if i >= n_old or inv[i] != self.inv[i] or sorted(nbrs[i]) != sorted(self.nbrs[i]):
                seed.add(i)
        # key r of atom i depends on keys r-1 of its (new) neighbours: grow by one bond per radius
        affected = [seed]
        for r in range(1, rmax + 1):
            s = set(affected[-1])
            for i in affected[-1]:
                s.update(j for _, j in nbrs[i])
            affected.append(s)
        keys = [list(inv)]
        for r in range(1, rmax + 1):
            prev = keys[-1]
            old = self.keys[r] if r < len(self.keys) else []
            cur = list(old) + [0] * (len(inv) - len(old))
            for i in affected[r]:
                ms = sorted(((prev[j] + lab * 0x9E3779B97F4A7C15) & MASK) for lab, j in nbrs[i])
                cur[i] = _h([r, prev[i], *ms])
            keys.append(cur[: len(inv)])
        self.graph, self.inv, self.nbrs, self.status, self.is_c, self.keys = new_graph, inv, nbrs, status, is_c, keys
        return self.p._emit(new_graph, keys, is_c, status)
