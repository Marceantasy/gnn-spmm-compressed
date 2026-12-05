"""Vertex reorderings and locality metrics (tasks 5.1 / 5.2, ADR-018).

A reordering is a permutation ``perm`` with ``perm[new_id] = old_id``. Applying
it relabels the graph as P A Pᵀ (rows *and* columns), and permutes X, y and the
split indices consistently, so every downstream result is the old result with
its rows permuted (equivariance; tested).

Orders:
  original  identity
  degree    descending degree (stable), hubs first
  bfs       breadth-first from the highest-degree vertex of each component
  rcm       reverse Cuthill–McKee (scipy), the classic bandwidth reducer
  cm        rcm reversed (= Cuthill–McKee): *identical* |i − j| locality, but RCM
            leaves the highest-degree rows at the end and CM puts them first. Our
            row-per-warp kernel is sensitive to that (heavy blocks dispatched last
            -> tail effect: arxiv F=16 2.24 ms with RCM vs 1.51 ms with CM, task 5.3),
            cuSPARSE is not; ``cm`` separates locality from scheduling order.

Locality (independent of any kernel): the per-edge index distance |i − j| in
the CSR — small distances mean neighbors' feature rows sit close in memory,
so gathered X rows are more likely to be reused from L2.
"""

from __future__ import annotations

import numpy as np

from .data import Graph

ORDERS = ("original", "degree", "bfs", "rcm", "cm")


def _to_scipy(g: Graph):
    import scipy.sparse as sp

    return sp.csr_matrix((np.ones(g.nnz, np.int8), g.col, g.rowptr), shape=(g.n, g.n))


def permutation(g: Graph, order: str) -> np.ndarray:
    """``perm[new] = old`` for the requested order (int64, a permutation of range(n))."""
    n = g.n
    if order == "original":
        return np.arange(n, dtype=np.int64)
    if order == "degree":
        return np.argsort(-g.degrees(), kind="stable").astype(np.int64)
    if order == "bfs":
        from scipy.sparse.csgraph import breadth_first_order

        A = _to_scipy(g)
        deg = g.degrees()
        seen = np.zeros(n, dtype=bool)
        out = []
        for root in np.argsort(-deg, kind="stable"):  # highest-degree unvisited vertex first
            if seen[root]:
                continue
            comp = breadth_first_order(A, root, directed=False, return_predecessors=False)
            seen[comp] = True
            out.append(comp)
        return np.concatenate(out).astype(np.int64)
    if order == "rcm":
        from scipy.sparse.csgraph import reverse_cuthill_mckee

        return reverse_cuthill_mckee(_to_scipy(g), symmetric_mode=True).astype(np.int64)
    if order == "cm":
        return permutation(g, "rcm")[::-1].copy()
    raise ValueError(f"order must be one of {ORDERS}")


def apply_permutation(g: Graph, perm: np.ndarray, name: str | None = None) -> Graph:
    """Relabel ``g`` so that new vertex i is old vertex ``perm[i]`` (P A Pᵀ, X[perm], ...)."""
    n = g.n
    perm = np.asarray(perm, dtype=np.int64)
    if perm.shape != (n,) or not np.array_equal(np.sort(perm), np.arange(n)):
        raise ValueError("perm must be a permutation of range(n)")
    inv = np.empty(n, dtype=np.int64)
    inv[perm] = np.arange(n)

    deg = g.degrees()[perm]
    rowptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(deg, out=rowptr[1:])
    # Edge e of new row i comes from old position rowptr_old[perm[i]] + (e - rowptr[i]).
    src = np.repeat(g.rowptr[:-1][perm] - rowptr[:-1], deg) + np.arange(g.nnz, dtype=np.int64)
    col = inv[g.col[src]]
    del src
    # Re-sort columns within each row (keys row·n + col are already grouped by row).
    rows = np.repeat(np.arange(n, dtype=np.int64), deg)
    keys = rows * n + col
    del rows, col
    keys.sort()
    col = (keys % n).astype(np.int32)
    del keys
    split = {k: np.sort(inv[v]) for k, v in g.split.items()}
    stats = dict(g.stats, reorder=name or "custom")
    return Graph(name=f"{g.name}_{name}" if name else g.name, n=n, rowptr=rowptr, col=col,
                 x=np.ascontiguousarray(g.x[perm]), y=g.y[perm], split=split, stats=stats)


def reorder(g: Graph, order: str) -> tuple[Graph, np.ndarray]:
    perm = permutation(g, order)
    return apply_permutation(g, perm, name=order), perm


def locality(g: Graph) -> dict:
    """Kernel-independent locality of the CSR: per-edge |i − j| statistics and bandwidth."""
    if g.nnz == 0:
        return dict(mean_dist=0.0, median_dist=0.0, p90_dist=0.0, bandwidth=0, mean_dist_frac=0.0)
    rows = np.repeat(np.arange(g.n, dtype=np.int64), g.degrees())
    d = np.abs(rows - g.col.astype(np.int64))
    del rows
    return dict(
        mean_dist=float(d.mean()),
        median_dist=float(np.median(d)),
        p90_dist=float(np.percentile(d, 90)),
        bandwidth=int(d.max()),
        mean_dist_frac=float(d.mean() / g.n),  # comparable across graph sizes
    )
