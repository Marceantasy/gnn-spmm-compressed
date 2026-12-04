"""Test-graph generators shared by every phase (task 1.6).

All return a canonical :class:`gnnspmm.data.Graph` (symmetric, no self-loops,
no duplicates, sorted columns). Note that A+I never has empty rows: to test
kernels on empty rows, feed them the CSR of A itself (``g.rowptr, g.col``).
"""

from __future__ import annotations

import numpy as np

from gnnspmm.data import Graph, canonicalize_edges


def from_edges(name, src, dst, n, F=8, seed=0) -> Graph:
    rowptr, col, st = canonicalize_edges(np.asarray(src, np.int64), np.asarray(dst, np.int64), n)
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((n, F)).astype(np.float32)
    y = rng.integers(0, 3, n).astype(np.int64)
    idx = rng.permutation(n)
    a, b = int(0.6 * n), int(0.8 * n)
    split = {"train": np.sort(idx[:a]), "valid": np.sort(idx[a:b]), "test": np.sort(idx[b:])}
    return Graph(name, n, rowptr, col, x, y, split, st)


def empty(n=6, **kw) -> Graph:
    """No edges at all: every row of A is empty."""
    return from_edges("empty", [], [], n, **kw)


def with_isolated(**kw) -> Graph:
    """Triangle 0-1-2, a pendant 3-4 (degree 1) and isolated nodes 5, 6, 7."""
    return from_edges("with_isolated", [0, 1, 2, 3], [1, 2, 0, 4], 8, **kw)


def path(n=10, **kw) -> Graph:
    return from_edges("path", np.arange(n - 1), np.arange(1, n), n, **kw)


def star(leaves=20, **kw) -> Graph:
    """Hub 0 connected to ``leaves`` leaves (each of degree 1)."""
    return from_edges("star", np.zeros(leaves, np.int64), np.arange(1, leaves + 1), leaves + 1, **kw)


def hub(neighbors=100_000, extra_nodes=50, seed=0, **kw) -> Graph:
    """One row with ≥ 10⁵ neighbors (node 0) plus a sparse random part, F small."""
    n = neighbors + 1 + extra_nodes
    rng = np.random.default_rng(seed)
    src = np.concatenate([np.zeros(neighbors, np.int64), rng.integers(1, n, 4 * extra_nodes)])
    dst = np.concatenate([np.arange(1, neighbors + 1), rng.integers(1, n, 4 * extra_nodes)])
    kw.setdefault("F", 4)
    return from_edges("hub", src, dst, n, seed=seed, **kw)


def power_law(n=2000, avg_deg=8, gamma=2.2, seed=0, **kw) -> Graph:
    """Chung-Lu random graph with power-law expected degrees (exponent ``gamma``)."""
    rng = np.random.default_rng(seed)
    w = (1 - rng.random(n)) ** (-1 / (gamma - 1))  # Pareto weights, min 1
    p = w / w.sum()
    m = n * avg_deg // 2
    src = rng.choice(n, m, p=p)
    dst = rng.choice(n, m, p=p)
    return from_edges("power_law", src, dst, n, seed=seed, **kw)


SMALL = {
    "empty": empty,
    "with_isolated": with_isolated,
    "path": path,
    "star": star,
    "power_law": power_law,
}
