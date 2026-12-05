"""Two-layer GCN with a selectable aggregation backend (task 4.2).

Layer: H' = Â (H W) — the dense product first, so the SpMM runs on the hidden
width (256) rather than the input width (602 on Reddit; ADR-004).

Backends (all compute the same Â = D^-1/2 (A+I) D^-1/2):
  torch_sparse  torch.sparse.mm on a CSR tensor with explicit values, *native*
                torch autograd (independent reference for the custom backward).
                On Reddit its backward transposes Â every step: +6.5 GB and ~30×
                slower than the forward, which does not fit 6 GB (task 4.4).
  torch_sparse_sym  torch.sparse.mm (cuSPARSE) for forward *and* backward through
                SymmetricAggregate (Âᵀ = Â): the Reddit-sized reference
  csr32         our CSR32 kernel (pattern of A+I, variant P) + SymmetricAggregate
  bitpacked     our bit-packed kernel (ADR-007)            + SymmetricAggregate
"""

from __future__ import annotations

from functools import partial

import torch
import torch.nn.functional as F
from torch import nn

from .autograd import symmetric_aggregate
from .data import Graph

BACKENDS = ("torch_sparse", "torch_sparse_sym", "csr32", "bitpacked")


class Aggregator:
    """Device-resident Â for one backend; ``agg(X)`` returns Â X with autograd.

    The op is a ``functools.partial`` over the device structure, never a lambda that
    captures ``self``: such a lambda forms a reference cycle (self -> _op -> self), so
    the GPU arrays would outlive the Aggregator until the cyclic GC runs. In task 4.4
    that kept previous backends' Â alive and filled the 6 GB VRAM (WDDM then spills
    to host memory and training stalls instead of raising OOM).
    """

    def __init__(self, g: Graph, backend: str, device="cuda"):
        if backend not in BACKENDS:
            raise ValueError(f"backend must be one of {BACKENDS}")
        self.backend = backend
        self.n = g.n
        if backend in ("torch_sparse", "torch_sparse_sym"):
            from .reference import adj_hat_csr

            self.A = adj_hat_csr(g, device=device)
            self._op = partial(torch.sparse.mm, self.A)
        elif backend == "csr32":
            from .spmm import DeviceCSR, gcn_aggregate_csr

            self.A = DeviceCSR.from_graph(g, device=device)
            self._op = partial(gcn_aggregate_csr, self.A)
        else:
            from .spmm import DeviceBitPacked, gcn_aggregate_bitpacked

            self.A = DeviceBitPacked.from_graph(g, device=device)
            self._op = partial(gcn_aggregate_bitpacked, self.A)

    def __call__(self, X: torch.Tensor) -> torch.Tensor:
        if self.backend == "torch_sparse":
            return self._op(X)  # native autograd
        return symmetric_aggregate(X, self._op)


class GCN(nn.Module):
    """2-layer GCN: logits = Â (drop(relu(Â (drop(X) W1) + b1)) W2) + b2."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float = 0.5):
        super().__init__()
        self.lin1 = nn.Linear(in_dim, hidden, bias=False)
        self.lin2 = nn.Linear(hidden, out_dim, bias=False)
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.b2 = nn.Parameter(torch.zeros(out_dim))
        self.dropout = dropout
        self.reset_parameters()

    def reset_parameters(self):
        """Same init as torch_geometric GCNConv (glorot weights, zero bias) for a fair comparison."""
        nn.init.xavier_uniform_(self.lin1.weight)
        nn.init.xavier_uniform_(self.lin2.weight)
        nn.init.zeros_(self.b1)
        nn.init.zeros_(self.b2)

    def forward(self, X: torch.Tensor, agg: Aggregator) -> torch.Tensor:
        h = F.dropout(X, self.dropout, self.training)
        h = agg(self.lin1(h)) + self.b1
        h = F.relu(h)
        h = F.dropout(h, self.dropout, self.training)
        return agg(self.lin2(h)) + self.b2


class PyGGCN(nn.Module):
    """Reference model (task 4.3): torch_geometric GCNConv × 2 on a sparse Â (``normalize=False``,
    self-loops already in Â) — never the edge_index scatter path (ADR-004)."""

    def __init__(self, in_dim: int, hidden: int, out_dim: int, dropout: float = 0.5):
        super().__init__()
        from torch_geometric.nn import GCNConv

        self.conv1 = GCNConv(in_dim, hidden, normalize=False, add_self_loops=False)
        self.conv2 = GCNConv(hidden, out_dim, normalize=False, add_self_loops=False)
        self.dropout = dropout

    def forward(self, X: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
        h = F.dropout(X, self.dropout, self.training)
        h = F.relu(self.conv1(h, adj))
        h = F.dropout(h, self.dropout, self.training)
        return self.conv2(h, adj)
