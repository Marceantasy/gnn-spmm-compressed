"""Bytes per edge, traffic models and effective bandwidth (task 2.5).

Everything is a pure function of (method, n, nnz, F, median_ms), so the
columns can be recomputed from any CSV (``add_metrics(df)``).

Per-method storage (``format_bytes``), in bytes:

  rowptr   offsets: int64 (8·(n+1)) for our kernels, int32 (4·(n+1)) for
           cuSPARSE / torch.sparse (they need offsets and indices of one type)
  index    column indices: 4·nnz for CSR32; bit-packed: 4·(ceil(nnz·b/32) + 2)
  values   explicit edge values: 4·nnz, or 0 for the binary (pattern) kernels
  aux      per-row vectors read by the kernel: dinv as row_scale (4·n)
  extra_x  extra full passes over n×F float32 outside the SpMM itself
           (csr32_binary_prescale: read X + write X⊙dinv = 2·n·F·4, plus dinv)

Traffic models (both include rowptr + index + values + aux + extra_x + Y written once, n·F·4):

  min     X read once:               + n·F·4      (ADR-009; lower bound, perfect reuse)
  gather  one X row per edge:        + nnz·F·4    (no reuse; X ≫ L2 makes this the
                                                    realistic regime on arxiv/Reddit)

  GB/s  = traffic / median time;  % of peak = GB/s / peak_bw_gbs (131.7 GB/s here).

Caveat: DRAM moves 32-byte sectors, so for F < 8 a gathered row costs 32 B, not
F·4 B; the gather model then *under*-estimates traffic (``gather`` is not a
strict upper bound for tiny F).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

F32 = 4


def bitpacked_width(method: str, n) -> np.ndarray:
    """b for "bitpacked" (⌈log₂ n⌉, ADR-007) or "bitpacked_b<NN>" (forced width, task 3.5)."""
    m = re.fullmatch(r"bitpacked_b(\d+)", method)
    if m:
        return np.asarray(int(m.group(1)), np.int64)
    return np.asarray(max(1, (int(n) - 1).bit_length()), np.int64)  # exact, as ADR-007


def format_bytes(method: str, n, nnz, F) -> dict:
    """Storage/aux bytes read by ``method`` besides X and Y (see module docstring)."""
    n, nnz, F = np.asarray(n, np.int64), np.asarray(nnz, np.int64), np.asarray(F, np.int64)
    z = np.zeros_like(nnz)
    if method in ("csr32_binary", "csr32_binary_prescale"):
        d = dict(rowptr=8 * (n + 1), index=4 * nnz, values=z, aux=F32 * n, extra_x=z)
        if method == "csr32_binary_prescale":
            d["extra_x"] = 2 * n * F * F32 + F32 * n
    elif method == "csr32_values":
        d = dict(rowptr=8 * (n + 1), index=4 * nnz, values=F32 * nnz, aux=z, extra_x=z)
    elif method == "bitpacked" or method.startswith("bitpacked_b"):
        # ADR-007 stream: ceil(nnz·b/32) words + 2 padding words; pattern only (dinv as row_scale)
        b = bitpacked_width(method, n)
        index = 4 * ((nnz * b + 31) // 32 + 2)
        d = dict(rowptr=8 * (n + 1), index=index, values=z, aux=F32 * n, extra_x=z)
    elif method.startswith("cusparse_") or method == "torch_sparse":
        d = dict(rowptr=4 * (n + 1), index=4 * nnz, values=F32 * nnz, aux=z, extra_x=z)
    else:
        raise KeyError(f"no byte model for method {method!r}")
    return d


def add_metrics(df: pd.DataFrame, peak_gbs: float | None = None) -> pd.DataFrame:
    """Return a copy of ``df`` with bytes/edge, traffic, GB/s and % of peak columns.

    Needs columns method, n, nnz, F, median_ms; the peak comes from ``peak_bw_gbs``
    (env metadata) unless given.
    """
    out = df.copy()
    parts = {k: np.zeros(len(df), np.int64) for k in ("rowptr", "index", "values", "aux", "extra_x")}
    for i, row in enumerate(df.itertuples(index=False)):
        for k, v in format_bytes(row.method, row.n, row.nnz, row.F).items():
            parts[k][i] = int(v)
    n, nnz, F = (df[c].to_numpy(np.int64) for c in ("n", "nnz", "F"))
    nnz_safe = np.maximum(nnz, 1)

    out["bytes_per_edge_index"] = parts["index"] / nnz_safe
    out["bytes_per_edge_values"] = parts["values"] / nnz_safe
    out["bytes_per_edge_rowptr"] = parts["rowptr"] / nnz_safe
    out["bytes_per_edge_format"] = (parts["index"] + parts["values"] + parts["rowptr"]) / nnz_safe

    fixed = parts["rowptr"] + parts["index"] + parts["values"] + parts["aux"] + parts["extra_x"]
    y = n * F * F32
    out["traffic_min_bytes"] = fixed + n * F * F32 + y
    out["traffic_gather_bytes"] = fixed + nnz * F * F32 + y

    sec = df["median_ms"].to_numpy(np.float64) * 1e-3
    out["gbs_min"] = out["traffic_min_bytes"] / sec / 1e9
    out["gbs_gather"] = out["traffic_gather_bytes"] / sec / 1e9
    if peak_gbs is None:
        peak_gbs = float(df["peak_bw_gbs"].iloc[0]) if "peak_bw_gbs" in df else np.nan
    out["pct_peak_min"] = 100 * out["gbs_min"] / peak_gbs
    out["pct_peak_gather"] = 100 * out["gbs_gather"] / peak_gbs
    return out
