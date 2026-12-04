"""Autograd for the custom aggregation kernels (task 4.1).

Â = D^-1/2 (A+I) D^-1/2 is symmetric, so for Y = Â X the gradient is
dL/dX = Âᵀ dL/dY = Â dL/dY: the backward pass is the *same* kernel applied to
the incoming gradient. ``SymmetricAggregate`` wraps any aggregation callable
``op(X) -> Â X`` (float32 CUDA kernels: csr32, bit-packed) with that rule.

Note: the kernels only exist in float32, so ``torch.autograd.gradcheck`` (which
needs float64) is applied to the Function's wiring with a float64 dense op, and
the real kernels are checked by comparing their gradients with torch.sparse's
native autograd in float32 (tests/test_autograd.py).
"""

from __future__ import annotations

from typing import Callable

import torch


class SymmetricAggregate(torch.autograd.Function):
    """Y = op(X) with dL/dX = op(dL/dY); valid only when op is a symmetric linear map."""

    @staticmethod
    def forward(ctx, X: torch.Tensor, op: Callable[[torch.Tensor], torch.Tensor]):
        ctx.op = op
        return op(X.contiguous())

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        # Incoming gradients can be non-contiguous (e.g. after a transpose); kernels need contiguous.
        return ctx.op(grad_out.contiguous()), None


def symmetric_aggregate(X: torch.Tensor, op: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
    return SymmetricAggregate.apply(X, op)
