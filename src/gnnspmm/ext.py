"""JIT loading of the CUDA extensions in csrc/ via torch.utils.cpp_extension.

All extensions are compiled for a single architecture (see CUDA_ARCH below and
docs/DECISIONS.md ADR-002). Build artifacts go to ~/.cache/torch_extensions
(outside OneDrive).
"""
from __future__ import annotations

import functools
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CSRC = REPO_ROOT / "csrc"

# RTX 3050 6GB Laptop GPU (GA107) -> compute capability 8.6.
CUDA_ARCH = os.environ.get("GNNSPMM_ARCH", "86")

COMMON_NVCC_FLAGS = [
    "-O3",
    # No --use_fast_math: it enables FTZ and approximate div/sqrt (ADR-002).
    "-lineinfo",  # source line info for Nsight Compute, no runtime cost.
    f"-gencode=arch=compute_{CUDA_ARCH},code=sm_{CUDA_ARCH}",
]
COMMON_CXX_FLAGS = ["-O3"]


def _load(name: str, sources: list[str], verbose: bool = False, extra_ldflags=None):
    # Restrict TORCH_CUDA_ARCH_LIST so torch does not add its own -gencode flags.
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", f"{CUDA_ARCH[0]}.{CUDA_ARCH[1:]}")
    from torch.utils.cpp_extension import load

    return load(
        name=name,
        sources=[str(CSRC / s) for s in sources],
        extra_cflags=COMMON_CXX_FLAGS,
        extra_cuda_cflags=COMMON_NVCC_FLAGS,
        extra_ldflags=extra_ldflags or [],
        verbose=verbose,
    )


@functools.cache
def trivial(verbose: bool = False):
    """Phase-0 smoke-test extension (axpy + compiled_arch)."""
    return _load("gnnspmm_trivial", ["trivial_kernel.cu"], verbose=verbose)


@functools.cache
def spmm_csr(verbose: bool = False):
    """CSR32 SpMM with implicit values, warp per row (task 2.1)."""
    return _load("gnnspmm_spmm_csr", ["spmm_csr.cu"], verbose=verbose)


@functools.cache
def spmm_cusparse(verbose: bool = False):
    """cuSPARSE SpMM baseline (task 2.3); links libcusparse from CUDA_HOME/lib64."""
    return _load("gnnspmm_spmm_cusparse", ["spmm_cusparse.cu"], verbose=verbose,
                 extra_ldflags=["-lcusparse"])


@functools.cache
def spmm_bitpacked(verbose: bool = False):
    """Bit-packed SpMM (task 3.2) + decode-only kernel (task 3.3), ADR-007."""
    return _load("gnnspmm_spmm_bitpacked", ["spmm_bitpacked.cu"], verbose=verbose)
