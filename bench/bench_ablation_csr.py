#!/usr/bin/env python
"""Ablation of the CSR32 kernel's work split (task 2.8, ADR-017).

    python bench/bench_ablation_csr.py --dataset arxiv
    python bench/bench_ablation_csr.py --dataset reddit --reps 20

Times csr32_binary for every (group G lanes per row, unroll U) and the default
cuSPARSE, per F. Small groups (G < 32) are only run for F <= 64 (they only
matter there). Writes results/ablation_csr_<dataset>_<YYYYMMDD-HHMM>.csv
(same harness, metadata and metric columns as bench_spmm.py).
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
from gnnspmm.envinfo import env_metadata  # noqa: E402
from gnnspmm.spmm import DeviceCSR, gcn_aggregate_cusparse, spmm_csr_binary  # noqa: E402

GROUPS = (8, 16, 32)
UNROLLS = (1, 4, 8)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--feat", type=int, nargs="+", default=[32, 64, 128, 256])
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--reps", type=int, default=50)
    ap.add_argument("--min-warmup-ms", type=float, default=300.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    meta = env_metadata()  # captured at start (ADR-015)
    g = load_dataset(args.dataset)
    A = DeviceCSR.from_graph(g, values=True)
    _ = A.rowptr32
    del g
    rows = []
    tk = dict(warmup=args.warmup, reps=args.reps, min_warmup_ms=args.min_warmup_ms)
    for F in args.feat:
        X = torch.randn(A.n, F, device="cuda", generator=torch.Generator("cuda").manual_seed(args.seed))
        Xs = X * A.dinv.unsqueeze(1)
        Yref = gcn_aggregate_cusparse(A, X, 0)
        base = dict(dataset=args.dataset, F=F, n=A.n, nnz=A.nnz, seed=args.seed)
        t = time_cuda(lambda: gcn_aggregate_cusparse(A, X, 0), **tk)
        rows.append({**base, "method": "cusparse_default", "group": -1, "unroll": -1, **t.as_dict()})
        print(f"{args.dataset} F={F:4d} cusparse_default {t.median_ms:9.3f} ms", flush=True)
        for G in GROUPS:
            if F > 64 and G < 32:
                continue
            for U in UNROLLS:
                fn = lambda G=G, U=U: spmm_csr_binary(A, Xs, A.dinv, group=G, unroll=U)  # noqa: E731
                torch.testing.assert_close(fn(), Yref, rtol=1e-4, atol=1e-5)
                t = time_cuda(fn, **tk)
                rows.append({**base, "method": "csr32_binary", "group": G, "unroll": U, **t.as_dict()})
                print(f"{args.dataset} F={F:4d} G={G:2d} U={U} {t.median_ms:9.3f} ms", flush=True)
        del X, Xs, Yref
        torch.cuda.empty_cache()
    path = write_csv(rows, "ablation_csr", args.dataset, args.out_dir, transform=add_metrics, meta=meta)
    print(f"wrote {path}")
    import pandas as pd

    warn_if_noisy(pd.read_csv(path))
    return path


if __name__ == "__main__":
    main()
