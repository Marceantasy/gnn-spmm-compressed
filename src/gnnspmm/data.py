"""Dataset loading and canonicalization (ADR-005).

Every graph goes through :func:`canonicalize_edges`, which returns the binary
adjacency A as CSR with:

* A symmetric (A <- A ∪ Aᵀ),
* no duplicate edges and no self-loops (A+I is built later, task 1.4),
* columns sorted ascending within each row,
* ``rowptr`` int64 and ``col`` int32 (ADR-010).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def data_root() -> Path:
    """Root for datasets (outside the repo and OneDrive, ADR-001)."""
    return Path(os.environ.get("GNNSPMM_DATA", Path.home() / "data" / "gnnspmm"))


@dataclass
class Graph:
    name: str
    n: int
    rowptr: np.ndarray  # int64 [n+1]
    col: np.ndarray  # int32 [nnz], sorted within each row
    x: np.ndarray  # float32 [n, F], C-contiguous
    y: np.ndarray  # int64 [n]
    split: dict[str, np.ndarray]  # "train"/"valid"/"test" -> int64 node ids
    stats: dict = field(default_factory=dict)  # canonicalization stats

    @property
    def nnz(self) -> int:
        return int(self.col.shape[0])

    def degrees(self) -> np.ndarray:
        return np.diff(self.rowptr)

    def to_scipy(self):
        import scipy.sparse as sp

        data = np.ones(self.nnz, dtype=np.float32)
        return sp.csr_matrix((data, self.col, self.rowptr), shape=(self.n, self.n))


def _dedup_sorted(keys: np.ndarray) -> np.ndarray:
    """Drop repeated values of an already sorted 1-D array."""
    if keys.size == 0:
        return keys
    keep = np.empty(keys.size, dtype=bool)
    keep[0] = True
    np.not_equal(keys[1:], keys[:-1], out=keep[1:])
    return keys[keep]


def canonicalize_edges(src, dst, n: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Directed edge list -> canonical symmetric CSR (rowptr int64, col int32).

    Memory-conscious: edges are encoded as int64 keys ``u*n + v`` and sorted
    in place, so the peak is a few int64 copies of the edge list (no scipy COO
    with int64 indices plus data).

    Returns ``(rowptr, col, stats)``, where ``stats`` records what the input
    contained: ``self_loops``, ``duplicates`` (directed, excluding self-loops),
    ``directed_unique`` and ``symmetric_input``.
    """
    src = np.asarray(src)
    dst = np.asarray(dst)
    if src.shape != dst.shape or src.ndim != 1:
        raise ValueError("src and dst must be 1-D arrays of equal length")
    if n >= 2**31:
        raise ValueError("n must fit in int32 (ADR-010)")
    m_in = int(src.size)
    if m_in and (min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= n):
        raise ValueError("edge endpoint out of range [0, n)")

    keys = src.astype(np.int64) * n + dst.astype(np.int64)
    loop = src == dst
    n_loops = int(np.count_nonzero(loop))
    if n_loops:
        keys = keys[~loop]
    del loop
    m_no_loops = int(keys.size)

    keys.sort()
    keys = _dedup_sorted(keys)
    m_dir = int(keys.size)

    # Add reversed edges, then sort + dedup again.
    rev = (keys % n) * n + keys // n
    both = np.concatenate([keys, rev])
    del keys, rev
    both.sort()
    both = _dedup_sorted(both)
    m_sym = int(both.size)

    rows = both // n
    col = (both - rows * n).astype(np.int32)
    del both
    counts = np.bincount(rows, minlength=n)
    del rows
    rowptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=rowptr[1:])

    stats = {
        "edges_in": m_in,
        "self_loops": n_loops,
        "duplicates": m_no_loops - m_dir,
        "directed_unique": m_dir,
        "symmetric_input": m_sym == m_dir,
        "nnz": m_sym,
    }
    return rowptr, col, stats


def _read_csv(path: Path, dtype) -> np.ndarray:
    import pandas as pd

    return pd.read_csv(path, header=None, dtype=dtype).to_numpy()


def _ensure_ogb_download(name: str, root: Path) -> Path:
    """Download an OGB node dataset if needed; return its directory.

    We read OGB's raw CSVs ourselves instead of using ``NodePropPredDataset``
    on every load: ogb 1.3.6 re-opens its processed file with ``torch.load``,
    which fails under torch >= 2.6 (``weights_only=True``). The first
    instantiation (download + process) does not hit that path.
    """
    d = root / name.replace("-", "_")
    if not (d / "raw" / "edge.csv.gz").exists():
        from ogb.nodeproppred import NodePropPredDataset

        NodePropPredDataset(name, root=str(root))
    return d


def load_arxiv(root: str | os.PathLike | None = None) -> Graph:
    """ogbn-arxiv (directed citation graph), symmetrized and canonicalized."""
    root = Path(root) if root is not None else data_root() / "raw"
    d = _ensure_ogb_download("ogbn-arxiv", root)
    n = int(_read_csv(d / "raw" / "num-node-list.csv.gz", np.int64)[0, 0])
    ei = _read_csv(d / "raw" / "edge.csv.gz", np.int64)  # [E, 2] (src, dst)
    rowptr, col, stats = canonicalize_edges(ei[:, 0], ei[:, 1], n)
    del ei
    x = _read_csv(d / "raw" / "node-feat.csv.gz", np.float32)
    y = _read_csv(d / "raw" / "node-label.csv.gz", np.int64).reshape(-1)
    split = {
        k: _read_csv(d / "split" / "time" / f"{k}.csv.gz", np.int64).reshape(-1)
        for k in ("train", "valid", "test")
    }
    return Graph(
        name="arxiv",
        n=n,
        rowptr=rowptr,
        col=col,
        x=np.ascontiguousarray(x, dtype=np.float32),
        y=y,
        split=split,
        stats=stats,
    )
