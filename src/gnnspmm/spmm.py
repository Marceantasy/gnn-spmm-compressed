"""Python API of the custom SpMM kernels.

``DeviceCSR`` holds the pattern of A+I on the GPU plus ``dinv``;
``gcn_aggregate_csr`` computes Â X as dinv ⊙ ((A+I) (dinv ⊙ X)) (ADR-006,
variant P). The pre-scaling of X is a separate elementwise torch op.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import ext
from .data import Graph
from .norm import add_self_loops, gcn_dinv


@dataclass
class DeviceCSR:
    n: int
    rowptr: torch.Tensor  # int64 [n+1]
    col: torch.Tensor  # int32 [nnz]
    dinv: torch.Tensor | None  # float32 [n] (deg(A+I)^-1/2), None without self-loops

    @property
    def nnz(self) -> int:
        return int(self.col.numel())

    @classmethod
    def from_arrays(cls, rowptr: np.ndarray, col: np.ndarray, device="cuda", dinv=None):
        n = int(rowptr.size - 1)
        if col.size and (col.min() < 0 or col.max() >= n):
            raise ValueError("column index out of range")  # the kernel trusts col
        return cls(
            n=n,
            rowptr=torch.from_numpy(np.ascontiguousarray(rowptr, np.int64)).to(device),
            col=torch.from_numpy(np.ascontiguousarray(col, np.int32)).to(device),
            dinv=None if dinv is None else torch.from_numpy(dinv).to(device),
        )

    @classmethod
    def from_graph(cls, g: Graph, device="cuda", self_loops: bool = True) -> "DeviceCSR":
        """Pattern of A+I with dinv (default) or of A alone (``self_loops=False``)."""
        if not self_loops:
            return cls.from_arrays(g.rowptr, g.col, device)
        rp, c = add_self_loops(g.rowptr, g.col, g.n)
        return cls.from_arrays(rp, c, device, dinv=gcn_dinv(rp))


def spmm_csr_binary(A: DeviceCSR, X: torch.Tensor, row_scale: torch.Tensor | None = None,
                    force_scalar: bool = False) -> torch.Tensor:
    """Y = diag(row_scale) · pattern(A) · X (no edge values)."""
    return ext.spmm_csr().spmm_csr_binary(A.rowptr, A.col, X, row_scale, force_scalar)


def gcn_aggregate_csr(A: DeviceCSR, X: torch.Tensor, force_scalar: bool = False) -> torch.Tensor:
    """Â X with Â = D^-1/2 (A+I) D^-1/2, using only the pattern of A+I (variant P)."""
    if A.dinv is None:
        raise ValueError("DeviceCSR without dinv: build it with self_loops=True")
    Xs = X * A.dinv.unsqueeze(1)
    return spmm_csr_binary(A, Xs, A.dinv, force_scalar)
