"""GCN normalization Â = D^{-1/2} (A+I) D^{-1/2} (ADR-005, ADR-006).

Kernels store only the pattern of A+I (``add_self_loops``) and apply the
normalization as row scalings with ``dinv`` = deg(A+I)^{-1/2}.
"""

from __future__ import annotations

import numpy as np


def add_self_loops(rowptr: np.ndarray, col: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    """Insert the diagonal exactly once into a canonical CSR (no self-loops, sorted cols).

    Returns ``(rowptr, col)`` of A+I, still int64/int32 with sorted columns.
    """
    deg = np.diff(rowptr)
    rows = np.repeat(np.arange(n, dtype=np.int32), deg)
    if np.any(rows == col):
        raise ValueError("input already has self-loops (canonicalize first)")
    after = col > rows  # entries that shift one slot right because i is inserted before them
    n_before = deg - np.bincount(rows[after], minlength=n)  # #cols < i in row i
    new_rowptr = rowptr + np.arange(n + 1, dtype=np.int64)
    new_col = np.empty(col.size + n, dtype=np.int32)
    pos = np.arange(col.size, dtype=np.int64) + rows + after
    new_col[pos] = col
    del pos, after, rows
    new_col[new_rowptr[:-1] + n_before] = np.arange(n, dtype=np.int32)
    return new_rowptr, new_col


def gcn_dinv(rowptr_with_loops: np.ndarray) -> np.ndarray:
    """deg(A+I)^{-1/2} in float32 (computed in float64, then rounded)."""
    deg = np.diff(rowptr_with_loops).astype(np.float64)
    if np.any(deg == 0):
        raise ValueError("zero degree: pass the CSR of A+I")
    return (1.0 / np.sqrt(deg)).astype(np.float32)


def normalized_values(rowptr_with_loops: np.ndarray, col: np.ndarray, dinv: np.ndarray) -> np.ndarray:
    """Explicit per-edge values of Â (float32), for baselines (cuSPARSE, torch.sparse)."""
    n = rowptr_with_loops.size - 1
    rows = np.repeat(np.arange(n), np.diff(rowptr_with_loops))
    return (dinv[rows].astype(np.float64) * dinv[col]).astype(np.float32)
