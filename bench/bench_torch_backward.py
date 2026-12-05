#!/usr/bin/env python
"""Cost of torch.sparse.mm's *native* backward vs its forward and vs our symmetric backward (ADR-020).

    python bench/bench_torch_backward.py --dataset reddit

For Y = Â X, torch's autograd computes dL/dX = Âᵀ dY by transposing the CSR
every step. On Reddit this needs several GB of temporaries (more than the 6 GB
VRAM: WDDM spills to host memory instead of raising OOM). Our backward reuses the
forward kernel because Âᵀ = Â. Each pass is run --reps times (no warmup beyond
one untimed call: the native backward takes seconds); median wall time with
synchronization, and peak extra memory over the resident Â.
Writes results/backward_<dataset>_<YYYYMMDD-HHMM>.csv.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import write_csv  # noqa: E402

from gnnspmm.data import load_dataset  # noqa: E402
from gnnspmm.envinfo import env_metadata  # noqa: E402
from gnnspmm.models import Aggregator  # noqa: E402


def timed(fn, reps):
    fn()
    torch.cuda.synchronize()
    ts, peaks = [], []
    for _ in range(reps):
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        t = time.perf_counter()
        fn()
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t)
        peaks.append(torch.cuda.max_memory_allocated() - base)
    return 1e3 * float(np.median(ts)), max(peaks) / 1e9


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--feat", type=int, nargs="+", default=[8, 41])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    meta = env_metadata()
    g = load_dataset(args.dataset)
    rows = []
    for backend in ("torch_sparse", "torch_sparse_sym", "csr32"):
        agg = Aggregator(g, backend)
        torch.cuda.synchronize()
        resident = torch.cuda.memory_allocated() / 1e9
        for F in args.feat:
            X = torch.randn(g.n, F, device="cuda", requires_grad=True)
            fwd_ms, fwd_gb = timed(lambda: agg(X), args.reps)

            def fwd_bwd():
                agg(X).sum().backward()
                X.grad = None

            fb_ms, fb_gb = timed(fwd_bwd, args.reps)
            rows.append({"dataset": args.dataset, "backend": backend, "F": F, "reps": args.reps,
                         "resident_gb": resident, "forward_ms": fwd_ms, "forward_peak_extra_gb": fwd_gb,
                         "backward_ms": fb_ms - fwd_ms, "fwd_bwd_peak_extra_gb": fb_gb})
            print(f"{args.dataset} {backend:16s} F={F:3d} forward {fwd_ms:8.1f} ms (+{fwd_gb:.2f} GB) | "
                  f"backward ≈ {fb_ms - fwd_ms:8.1f} ms (peak fwd+bwd +{fb_gb:.2f} GB)", flush=True)
            del X
        del agg
        torch.cuda.empty_cache()
    path = write_csv(rows, "backward", args.dataset, args.out_dir, meta=meta)
    print(f"wrote {path}")
    return path


if __name__ == "__main__":
    main()
