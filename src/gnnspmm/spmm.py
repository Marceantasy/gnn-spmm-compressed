"""Python API of the custom SpMM kernels.

``DeviceCSR`` holds the pattern of A+I on the GPU plus ``dinv`` and,
optionally, Â's explicit float32 values. Every aggregation below has the
signature ``f(A: DeviceCSR, X) -> Â X`` so the benchmark harness can run them
interchangeably:

* ``gcn_aggregate_csr``        — binary pattern, dinv ⊙ ((A+I)(dinv ⊙ X)) (ADR-006 P)
* ``gcn_aggregate_csr_values`` — explicit values (1:1 with cuSPARSE/torch.sparse)
* ``gcn_aggregate_cusparse``   — cusparseSpMM baseline (explicit values, ``alg`` 0–3)
* ``gcn_aggregate_bitpacked``  — bit-packed column indices (ADR-007), same kernel as CSR32
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from . import ext
from .data import Graph
from .norm import add_self_loops, gcn_dinv, normalized_values


@dataclass
class DeviceCSR:
    n: int
    rowptr: torch.Tensor  # int64 [n+1]
    col: torch.Tensor  # int32 [nnz]
    dinv: torch.Tensor | None  # float32 [n] (deg(A+I)^-1/2), None without self-loops
    values: torch.Tensor | None = None  # float32 [nnz] of Â (only if requested)
    _rowptr32: torch.Tensor | None = None  # int32 copy for cuSPARSE, built once on demand

    @property
    def nnz(self) -> int:
        return int(self.col.numel())

    @property
    def rowptr32(self) -> torch.Tensor:
        """int32 row offsets (cuSPARSE needs offsets and column indices of the same type)."""
        if self._rowptr32 is None:
            if self.nnz >= 2**31:
                raise ValueError("nnz too large for int32 row offsets")
            self._rowptr32 = self.rowptr.to(torch.int32)
        return self._rowptr32

    @classmethod
    def from_arrays(cls, rowptr: np.ndarray, col: np.ndarray, device="cuda", dinv=None,
                    values=None):
        n = int(rowptr.size - 1)
        if col.size and (col.min() < 0 or col.max() >= n):
            raise ValueError("column index out of range")  # the kernel trusts col
        return cls(
            n=n,
            rowptr=torch.from_numpy(np.ascontiguousarray(rowptr, np.int64)).to(device),
            col=torch.from_numpy(np.ascontiguousarray(col, np.int32)).to(device),
            dinv=None if dinv is None else torch.from_numpy(dinv).to(device),
            values=None if values is None else torch.from_numpy(values).to(device),
        )

    @classmethod
    def from_graph(cls, g: Graph, device="cuda", self_loops: bool = True,
                   values: bool = False) -> "DeviceCSR":
        """Pattern of A+I with dinv (default) or of A alone (``self_loops=False``).

        ``values=True`` also uploads Â's float32 values (+4 B/edge: 459 MB on Reddit).
        """
        if not self_loops:
            if values:
                raise ValueError("Â values need self-loops")
            return cls.from_arrays(g.rowptr, g.col, device)
        rp, c = add_self_loops(g.rowptr, g.col, g.n)
        dinv = gcn_dinv(rp)
        vals = normalized_values(rp, c, dinv) if values else None
        return cls.from_arrays(rp, c, device, dinv=dinv, values=vals)


def spmm_csr_binary(A: DeviceCSR, X: torch.Tensor, row_scale: torch.Tensor | None = None,
                    force_scalar: bool = False, group: int = 0, unroll: int = 8) -> torch.Tensor:
    """Y = diag(row_scale) · pattern(A) · X (no edge values).

    ``group``: lanes per row (0 = auto = 32; 8/16 for the ablation, ADR-017).
    ``unroll``: neighbors with loads in flight per step (8 default; 1/4 for the ablation).
    """
    return ext.spmm_csr().spmm_csr_binary(A.rowptr, A.col, X, row_scale, force_scalar,
                                          group, unroll)


def gcn_aggregate_csr(A: DeviceCSR, X: torch.Tensor, force_scalar: bool = False,
                      group: int = 0, unroll: int = 8) -> torch.Tensor:
    """Â X with Â = D^-1/2 (A+I) D^-1/2, using only the pattern of A+I (variant P)."""
    if A.dinv is None:
        raise ValueError("DeviceCSR without dinv: build it with self_loops=True")
    Xs = X * A.dinv.unsqueeze(1)
    return spmm_csr_binary(A, Xs, A.dinv, force_scalar, group, unroll)


def spmm_csr_values(A: DeviceCSR, X: torch.Tensor, force_scalar: bool = False,
                    group: int = 0, unroll: int = 8) -> torch.Tensor:
    """Y = A · X with A's explicit float32 values (``A.values``)."""
    if A.values is None:
        raise ValueError("DeviceCSR without values: build it with values=True")
    return ext.spmm_csr().spmm_csr_values(A.rowptr, A.col, A.values, X, force_scalar,
                                          group, unroll)


def gcn_aggregate_csr_values(A: DeviceCSR, X: torch.Tensor, force_scalar: bool = False,
                             group: int = 0, unroll: int = 8) -> torch.Tensor:
    """Â X with Â's values stored per edge (task 2.2)."""
    return spmm_csr_values(A, X, force_scalar, group, unroll)


CUSPARSE_ALGS = {"default": 0, "csr_alg1": 1, "csr_alg2": 2, "csr_alg3": 3}


def gcn_aggregate_cusparse(A: DeviceCSR, X: torch.Tensor, alg: int | str = 0) -> torch.Tensor:
    """Â X via ``cusparseSpMM`` (task 2.3). ``alg``: 0/"default", 1–3/"csr_alg1".."csr_alg3"."""
    if A.values is None:
        raise ValueError("DeviceCSR without values: build it with values=True")
    alg = CUSPARSE_ALGS[alg] if isinstance(alg, str) else alg
    return ext.spmm_cusparse().spmm_cusparse(A.rowptr32, A.col, A.values, X, alg)



@dataclass
class DeviceBitPacked:
    """Pattern of A+I with bit-packed column indices on the GPU (ADR-007), plus dinv."""

    n: int
    b: int
    nnz: int
    rowptr: torch.Tensor  # int64 [n+1]
    words: torch.Tensor  # int32 view of the uint32 stream (+2 zero padding words)
    dinv: torch.Tensor | None

    @property
    def index_bytes(self) -> int:
        return int(self.words.numel()) * 4

    @classmethod
    def from_packed(cls, m, device="cuda", dinv=None) -> "DeviceBitPacked":
        """From a host ``formats.bitpacked.BitPackedCSR``."""
        return cls(
            n=m.n, b=m.b, nnz=m.nnz,
            rowptr=torch.from_numpy(np.ascontiguousarray(m.rowptr, np.int64)).to(device),
            words=torch.from_numpy(m.words.view(np.int32)).to(device),
            dinv=None if dinv is None else torch.from_numpy(dinv).to(device),
        )

    @classmethod
    def from_graph(cls, g: Graph, device="cuda", self_loops: bool = True,
                   b: int | None = None) -> "DeviceBitPacked":
        """Pattern of A+I (default) or A. ``b`` forces a wider width (task 3.5), else ⌈log₂ n⌉."""
        from .formats.bitpacked import encode

        if self_loops:
            rp, c = add_self_loops(g.rowptr, g.col, g.n)
            dinv = gcn_dinv(rp)
        else:
            rp, c, dinv = g.rowptr, g.col, None
        return cls.from_packed(encode(rp, c, g.n, b=b), device, dinv)


def spmm_bitpacked_binary(A: DeviceBitPacked, X: torch.Tensor,
                          row_scale: torch.Tensor | None = None, force_scalar: bool = False,
                          group: int = 0, unroll: int = 8) -> torch.Tensor:
    """Y = diag(row_scale) · pattern(A) · X with bit-packed indices."""
    return ext.spmm_bitpacked().spmm_bitpacked(A.rowptr, A.words, A.b, A.nnz, X, row_scale,
                                               force_scalar, group, unroll)


def gcn_aggregate_bitpacked(A: DeviceBitPacked, X: torch.Tensor, force_scalar: bool = False,
                            group: int = 0, unroll: int = 8) -> torch.Tensor:
    """Â X from the bit-packed pattern of A+I (variant P, as ``gcn_aggregate_csr``)."""
    if A.dinv is None:
        raise ValueError("DeviceBitPacked without dinv: build it with self_loops=True")
    Xs = X * A.dinv.unsqueeze(1)
    return spmm_bitpacked_binary(A, Xs, A.dinv, force_scalar, group, unroll)


def bitunpack(A: DeviceBitPacked) -> torch.Tensor:
    """Decode-only kernel (task 3.3): all column indices as int32 on the GPU."""
    return ext.spmm_bitpacked().bitunpack(A.words, A.b, A.nnz)
