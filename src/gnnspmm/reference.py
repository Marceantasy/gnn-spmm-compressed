"""Reference aggregation Y = Â X with torch.sparse (CSR, explicit values) and dense.

Every custom kernel is checked against :func:`ref_spmm` (ADR-009).
"""

from __future__ import annotations

import numpy as np
import torch

from .data import Graph
from .norm import add_self_loops, gcn_dinv, normalized_values


def adj_hat_arrays(g: Graph) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(rowptr, col, values) of Â = D^{-1/2}(A+I)D^{-1/2} on the host."""
    rp, c = add_self_loops(g.rowptr, g.col, g.n)
    vals = normalized_values(rp, c, gcn_dinv(rp))
    return rp, c, vals


def adj_hat_csr(g: Graph, device="cuda", index_dtype=torch.int32) -> torch.Tensor:
    """Â as a ``torch.sparse_csr_tensor`` (float32 values).

    int32 indices by default: half the index memory of int64 (matters on
    Reddit, ADR-004) and supported by cuSPARSE. Requires nnz < 2**31.
    """
    rp, c, vals = adj_hat_arrays(g)
    if index_dtype == torch.int32 and rp[-1] >= 2**31:
        raise ValueError("nnz too large for int32 CSR indices")
    return torch.sparse_csr_tensor(
        torch.from_numpy(rp).to(index_dtype),
        torch.from_numpy(c).to(index_dtype),
        torch.from_numpy(vals),
        size=(g.n, g.n),
        check_invariants=False,  # canonical by construction; checking costs on Reddit
    ).to(device)


def ref_spmm(A: torch.Tensor | Graph, X: torch.Tensor) -> torch.Tensor:
    """Y = Â X. ``A`` is an :func:`adj_hat_csr` tensor or a Graph (built on X's device)."""
    if isinstance(A, Graph):
        A = adj_hat_csr(A, device=X.device)
    return torch.sparse.mm(A, X)


def adj_hat_dense(g: Graph, dtype=np.float64) -> np.ndarray:
    """Dense Â (small graphs only, for tests)."""
    if g.n > 20_000:
        raise ValueError("dense Â only for small graphs")
    rp, c, _ = adj_hat_arrays(g)
    dinv = 1.0 / np.sqrt(np.diff(rp).astype(np.float64))
    rows = np.repeat(np.arange(g.n), np.diff(rp))
    D = np.zeros((g.n, g.n), dtype=dtype)
    D[rows, c] = dinv[rows] * dinv[c]
    return D
