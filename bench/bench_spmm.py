#!/usr/bin/env python
"""SpMM benchmark: Y = Â X for every method, over several feature widths (task 2.4).

    python bench/bench_spmm.py --dataset arxiv                 # F = 32 64 128 256
    python bench/bench_spmm.py --dataset reddit --feat 32 64 128 256 --flush-l2

Writes results/spmm_<dataset>_<YYYYMMDD-HHMM>.csv. Each method is checked
against torch.sparse (ADR-009 tolerances) before it is timed. The CSV includes
bytes/edge, traffic (min and gather models), GB/s and % of peak (bench/metrics.py).

Methods (all on the same device-resident Â):
  csr32_binary          our kernel, pattern of A+I; X already pre-scaled by dinv
                        (in a GCN the pre-scaling fuses into the previous op)
  csr32_binary_prescale same, timing also the X ⊙ dinv pass
  csr32_values          our kernel with explicit float32 values
  cusparse_<alg>        cusparseSpMM, alg ∈ default, csr_alg1..3
  torch_sparse          torch.sparse.mm on a CSR tensor sharing the same arrays
  bitpacked             bit-packed indices, b = ⌈log₂ n⌉ (ADR-007; same kernel as csr32_binary)
  bitpacked_b24/_b32    forced byte/word-aligned widths (task 3.5: cost of unaligned decode)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import time_cuda, warn_if_noisy, write_csv  # noqa: E402
from metrics import add_metrics  # noqa: E402

from gnnspmm.data import load_dataset  # noqa: E402
from gnnspmm.spmm import (  # noqa: E402
    CUSPARSE_ALGS,
    DeviceBitPacked,
    DeviceCSR,
    gcn_aggregate_csr,
    gcn_aggregate_csr_values,
    gcn_aggregate_cusparse,
    spmm_bitpacked_binary,
    spmm_csr_binary,
)

BITPACKED_METHODS = {"bitpacked": None, "bitpacked_b24": 24, "bitpacked_b32": 32}
ALL_METHODS = (
    ["csr32_binary", "csr32_binary_prescale", "csr32_values"]
    + [f"cusparse_{a}" for a in CUSPARSE_ALGS]
    + ["torch_sparse"]
    + list(BITPACKED_METHODS)
)
# cuSPARSE CSR_ALG1 is 3–4.5× slower than the default with row-major X on both
# datasets and never wins (spmm_{arxiv,reddit}_20261204-*.csv); on Reddit it took
# ~1/3 of a 20-min run. Excluded by default; pass --methods ... cusparse_csr_alg1 to include it.
DEFAULT_METHODS = [m for m in ALL_METHODS if m != "cusparse_csr_alg1"]


def make_methods(A: DeviceCSR, X: torch.Tensor, packed: dict | None = None) -> dict:
    """name -> zero-arg callable computing Â X. Inputs are built here, outside timing.

    ``packed``: method name -> DeviceBitPacked (same A+I, built once per run).
    """
    Xs = X * A.dinv.unsqueeze(1)
    T = torch.sparse_csr_tensor(A.rowptr32, A.col, A.values, size=(A.n, A.n),
                                check_invariants=False)
    m = {
        "csr32_binary": lambda: spmm_csr_binary(A, Xs, A.dinv),
        "csr32_binary_prescale": lambda: gcn_aggregate_csr(A, X),
        "csr32_values": lambda: gcn_aggregate_csr_values(A, X),
        "torch_sparse": lambda: torch.sparse.mm(T, X),
    }
    for a in CUSPARSE_ALGS:
        m[f"cusparse_{a}"] = lambda a=a: gcn_aggregate_cusparse(A, X, a)
    for name, B in (packed or {}).items():  # pre-scaled X, like csr32_binary
        m[name] = lambda B=B: spmm_bitpacked_binary(B, Xs, B.dinv)
    return m


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--feat", type=int, nargs="+", default=[32, 64, 128, 256])
    ap.add_argument("--methods", nargs="+", default=DEFAULT_METHODS, choices=ALL_METHODS)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--flush-l2", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--min-warmup-ms", type=float, default=300.0,
                    help="minimum warmup wall time per configuration (GPU clock ramp-up)")
    args = ap.parse_args(argv)
    if args.warmup < 10 or args.reps < 50:
        print("warning: ADR-009 asks for warmup >= 10 and reps >= 50", file=sys.stderr)

    # Capture metadata (git commit, versions) *now*: the run can take ~20 min and the
    # tree must not be allowed to change what the CSV says was measured.
    from gnnspmm.envinfo import env_metadata

    meta = env_metadata()
    g = load_dataset(args.dataset)
    A = DeviceCSR.from_graph(g, values=True)
    _ = A.rowptr32  # build once, outside timing
    packed = {name: DeviceBitPacked.from_graph(g, b=b)
              for name, b in BITPACKED_METHODS.items() if name in args.methods}
    del g
    rows = []
    for F in args.feat:
        gen = torch.Generator(device="cuda").manual_seed(args.seed)
        X = torch.randn(A.n, F, device="cuda", generator=gen)
        methods = make_methods(A, X, packed)
        Yref = methods["torch_sparse"]()
        for name in args.methods:
            fn = methods[name]
            Y = fn()
            err = (Y - Yref).abs().max().item() if Y.numel() else 0.0
            torch.testing.assert_close(Y, Yref, rtol=1e-4, atol=1e-5,
                                       msg=lambda msg: f"{name} F={F}: {msg}")
            del Y
            t = time_cuda(fn, warmup=args.warmup, reps=args.reps, flush_l2=args.flush_l2,
                          min_warmup_ms=args.min_warmup_ms)
            b = packed[name].b if name in packed else None
            row = {"dataset": args.dataset, "method": name, "F": F, "n": A.n, "nnz": A.nnz, "b": b,
                   "max_abs_err_vs_torch": err, "seed": args.seed,
                   **t.as_dict()}
            rows.append(row)
            print(f"{args.dataset:7s} F={F:4d} {name:22s} median {t.median_ms:8.3f} ms "
                  f"[p10 {t.p10_ms:.3f}, p90 {t.p90_ms:.3f}]", flush=True)
        del X, Yref, methods
        torch.cuda.empty_cache()
    path = write_csv(rows, "spmm", args.dataset, args.out_dir, transform=add_metrics, meta=meta)
    print(f"wrote {path}")
    import pandas as pd

    warn_if_noisy(pd.read_csv(path))
    _print_summary(path)
    return path


def _print_summary(path):
    import pandas as pd

    df = pd.read_csv(path)
    print("\nGB/s, gather model (pct_peak_* columns in the CSV):")
    piv = df.pivot(index="method", columns="F", values="gbs_gather").round(1)
    print(piv.to_string())
    print(f"peak {df.peak_bw_gbs.iloc[0]} GB/s; min-model GB/s in column gbs_min")


if __name__ == "__main__":
    main()
