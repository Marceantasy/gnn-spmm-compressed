#!/usr/bin/env python
"""Decode-only cost of the bit-packed format (tasks 3.3/3.4, ADR-007).

    python bench/bench_decode.py --dataset reddit

Times, on the A+I pattern: ``bitunpack`` (packed stream -> int32 columns) for
b = ⌈log₂ n⌉, 24 and 32, and a device copy of the int32 ``col`` array as the
reference "decode" of plain CSR32 (same output bytes). Writes
results/decode_<dataset>_<YYYYMMDD-HHMM>.csv with bytes read/written and GB/s.

These kernels take ~0.1 ms, and intermittent interference from other GPU clients
under Windows/WDDM inflated whole 50-rep medians by up to 2.5× (task 3.4). So
each one is timed in ``--rounds`` rounds of ``--reps`` and the round with the
lowest median is reported ("best of rounds"); all round medians are kept in
the CSV (ADR-009 exception for sub-millisecond kernels, see ADR-019).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from harness import time_cuda, warn_if_noisy, write_csv  # noqa: E402

from gnnspmm.data import load_dataset  # noqa: E402
from gnnspmm.envinfo import env_metadata  # noqa: E402
from gnnspmm.spmm import DeviceBitPacked, DeviceCSR, bitunpack  # noqa: E402


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--widths", type=int, nargs="+", default=[0, 24, 32], help="0 = ⌈log₂ n⌉")
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--rounds", type=int, default=5)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    meta = env_metadata()
    g = load_dataset(args.dataset)
    C = DeviceCSR.from_graph(g)
    rows = []
    base = dict(dataset=args.dataset, n=C.n, nnz=C.nnz)

    def best_of_rounds(fn):
        ts = [time_cuda(fn, reps=args.reps) for _ in range(args.rounds)]
        best = min(ts, key=lambda t: t.median_ms)
        extra = {"rounds": args.rounds,
                 "round_medians_ms": " ".join(f"{t.median_ms:.4f}" for t in ts)}
        return best, extra

    t, extra = best_of_rounds(lambda: C.col.clone())
    rows.append({**base, "method": "col_copy_int32", "b": 32, "bytes_read": 4 * C.nnz,
                 "bytes_written": 4 * C.nnz, **t.as_dict(), **extra})
    print(f"{args.dataset} col copy {t.median_ms:.3f} ms  rounds {extra['round_medians_ms']}", flush=True)
    for w in args.widths:
        B = DeviceBitPacked.from_graph(g, b=w or None)
        assert torch.equal(bitunpack(B), C.col)
        t, extra = best_of_rounds(lambda: bitunpack(B))
        rows.append({**base, "method": f"bitunpack_b{B.b}", "b": B.b, "bytes_read": B.index_bytes,
                     "bytes_written": 4 * C.nnz, **t.as_dict(), **extra})
        print(f"{args.dataset} bitunpack b={B.b} {t.median_ms:.3f} ms  rounds {extra['round_medians_ms']}",
              flush=True)
        del B

    def gbs(df):
        df["gbs"] = (df.bytes_read + df.bytes_written) / (df.median_ms * 1e-3) / 1e9
        df["pct_peak"] = 100 * df.gbs / df.peak_bw_gbs
        return df

    path = write_csv(rows, "decode", args.dataset, args.out_dir, transform=gbs, meta=meta)
    print(f"wrote {path}")
    import pandas as pd

    warn_if_noisy(pd.read_csv(path))
    return path


if __name__ == "__main__":
    main()
