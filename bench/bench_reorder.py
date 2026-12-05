#!/usr/bin/env python
"""Locality vs. compression: 4 vertex orders × 2 formats (task 5.3, ADR-018).

    python bench/bench_reorder.py --dataset arxiv
    python bench/bench_reorder.py --dataset reddit --feat 16 32 64 128

For each order (original, degree, bfs, rcm, cm) the graph is relabeled (P A Pᵀ),
and Â X is timed with
  csr32_binary   our CSR32 kernel (pattern of A+I)       -> locality only
  bitpacked      same kernel, bit-packed indices (b=18)  -> locality + fixed compression
  cusparse_default                                       -> context
Effect of locality   = Δ time of csr32_binary across orders.
Effect of compression = Δ time between formats at a fixed order.
Kernel-independent locality (task 5.2: mean/median/p90 |i − j|, bandwidth) is
added as columns. Permutations are cached in $GNNSPMM_DATA/processed/.
Writes results/reorder_<dataset>_<YYYYMMDD-HHMM>.csv.

Consistency check: csr32_binary and bitpacked are the same kernel with bit-identical
output, so their times must agree. A whole-batch interference episode (~100 ms)
inflates a median without raising the p10–p90 spread (seen once: 2.05 vs 1.56 ms);
if the pair differs by > 10 %, both are re-measured (up to 2 retries, logged in
the ``retries`` column).
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import time_cuda, warn_if_noisy, write_csv  # noqa: E402
from metrics import add_metrics  # noqa: E402

from gnnspmm.data import data_root, load_dataset  # noqa: E402
from gnnspmm.envinfo import env_metadata  # noqa: E402
from gnnspmm.reorder import ORDERS, apply_permutation, locality, permutation  # noqa: E402
from gnnspmm.spmm import (  # noqa: E402
    DeviceBitPacked,
    DeviceCSR,
    gcn_aggregate_cusparse,
    spmm_bitpacked_binary,
    spmm_csr_binary,
)


def cached_permutation(g, dataset: str, order: str) -> tuple[np.ndarray, float]:
    """Permutation from cache, or computed (and cached). Returns (perm, seconds to compute)."""
    path = data_root() / "processed" / f"{dataset}_perm_{order}.npy"
    if path.exists():
        perm = np.load(path)
        if perm.shape == (g.n,):
            return perm, float("nan")
    t = time.perf_counter()
    perm = permutation(g, order)
    dt = time.perf_counter() - t
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, perm)
    return perm, dt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--orders", nargs="+", default=list(ORDERS), choices=ORDERS)
    ap.add_argument("--feat", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--no-cusparse", action="store_true")
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    meta = env_metadata()  # captured at start (ADR-015)
    g0 = load_dataset(args.dataset)
    rows = []
    for order in args.orders:
        perm, perm_s = cached_permutation(g0, args.dataset, order)
        g = apply_permutation(g0, perm, name=order)
        loc = locality(g)
        print(f"{args.dataset} {order:9s} mean|i-j| {loc['mean_dist']:.0f} "
              f"({100 * loc['mean_dist_frac']:.1f}% of n), bandwidth {loc['bandwidth']}", flush=True)
        C = DeviceCSR.from_graph(g, values=not args.no_cusparse)
        if not args.no_cusparse:
            _ = C.rowptr32
        B = DeviceBitPacked.from_graph(g)
        del g
        for F in args.feat:
            X = torch.randn(C.n, F, device="cuda", generator=torch.Generator("cuda").manual_seed(args.seed))
            Xs = X * C.dinv.unsqueeze(1)
            methods = {
                "csr32_binary": lambda: spmm_csr_binary(C, Xs, C.dinv),
                "bitpacked": lambda: spmm_bitpacked_binary(B, Xs, B.dinv),
            }
            if not args.no_cusparse:
                methods["cusparse_default"] = lambda: gcn_aggregate_cusparse(C, X, 0)
            Yref = methods["csr32_binary"]()
            if not args.no_cusparse:  # independent check of the reordered graph
                torch.testing.assert_close(methods["cusparse_default"](), Yref, rtol=1e-4, atol=1e-5)
            assert torch.equal(methods["bitpacked"](), Yref)  # same kernel, same summation order
            tk = dict(warmup=args.warmup, reps=args.reps)
            times = {name: time_cuda(fn, **tk) for name, fn in methods.items()}
            retries = 0
            while retries < 2:
                a, b = times["csr32_binary"].median_ms, times["bitpacked"].median_ms
                if abs(a - b) / min(a, b) <= 0.10:
                    break
                retries += 1
                print(f"  consistency: csr32 {a:.3f} vs bitpacked {b:.3f} ms -> re-measuring both", flush=True)
                for name in ("csr32_binary", "bitpacked"):
                    times[name] = time_cuda(methods[name], **tk)
            for name, t in times.items():
                rows.append({"dataset": args.dataset, "order": order, "method": name, "F": F,
                             "n": C.n, "nnz": C.nnz, "b": B.b if name == "bitpacked" else None,
                             "perm_seconds": perm_s, **loc, "seed": args.seed, "retries": retries,
                             **t.as_dict()})
                print(f"{args.dataset} {order:9s} F={F:4d} {name:16s} {t.median_ms:9.3f} ms", flush=True)
            del X, Xs, Yref
        del C, B
        torch.cuda.empty_cache()
    path = write_csv(rows, "reorder", args.dataset, args.out_dir, transform=add_metrics, meta=meta)
    print(f"wrote {path}")
    import pandas as pd

    df = pd.read_csv(path)
    warn_if_noisy(df)
    base = df[(df.order == "original") & (df.method == "csr32_binary")].set_index("F").median_ms
    df["rel_to_original_csr32"] = df.median_ms / df.F.map(base)
    print(df.pivot_table(index=["order", "method"], columns="F", values="rel_to_original_csr32").round(3).to_string())
    return path


if __name__ == "__main__":
    main()
