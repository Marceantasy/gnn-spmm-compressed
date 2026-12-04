#!/usr/bin/env python
"""Print what a dataset's raw graph contained and what the canonical CSR looks like.

    python scripts/inspect_dataset.py reddit            # uses the processed cache
    python scripts/inspect_dataset.py reddit --rebuild  # re-process; peak RAM is meaningful

Input stats (before canonicalization, ADR-005): self-loops, duplicate edges,
whether the input was already symmetric. Output: n, nnz, degree histogram.
"""

import argparse
import resource
import time

import numpy as np

from gnnspmm.data import cache_path, load_dataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("name")
    ap.add_argument("--rebuild", action="store_true", help="ignore the cache and re-process")
    args = ap.parse_args()

    t = time.perf_counter()
    g = load_dataset(args.name, rebuild=args.rebuild)
    dt = time.perf_counter() - t
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20  # KiB -> GiB

    s = g.stats
    deg = g.degrees()
    print(f"dataset           {g.name}   (cache: {cache_path(g.name)})")
    print(f"load time         {dt:.1f} s ({'rebuilt' if args.rebuild else 'cache if present'})")
    print(f"peak RSS          {peak_gb:.2f} GiB")
    print(f"n                 {g.n:,}")
    print(f"features          {g.x.shape[1]}  classes {int(g.y.max()) + 1}")
    print("split             " + ", ".join(f"{k}={len(v):,}" for k, v in g.split.items()))
    print("--- raw input (before canonicalization) ---")
    print(f"edges (directed)  {s['edges_in']:,}")
    print(f"self-loops        {s['self_loops']:,}")
    print(f"duplicates        {s['duplicates']:,}")
    print(f"unique directed   {s['directed_unique']:,}")
    print(f"symmetric input   {s['symmetric_input']}")
    if "nonunit_weights" in s:
        print(f"non-unit weights  {s['nonunit_weights']:,}")
    print("--- canonical A (symmetric, no self-loops, no duplicates) ---")
    print(f"nnz(A)            {g.nnz:,}   nnz(A+I) {g.nnz + g.n:,}")
    print(f"degree            min {deg.min()}  median {int(np.median(deg))}  "
          f"mean {deg.mean():.1f}  max {deg.max():,}  isolated {int((deg == 0).sum()):,}")
    print("degree histogram (power-of-2 bins):")
    edges = [0, 1] + [2**k for k in range(1, int(np.log2(max(deg.max(), 1))) + 2)]
    hist, _ = np.histogram(deg, bins=edges)
    for lo, hi, c in zip(edges[:-1], edges[1:], hist):
        if c:
            print(f"  [{lo:>6}, {hi:>6})  {c:>8,}  {'#' * int(np.ceil(60 * c / hist.max()))}")


if __name__ == "__main__":
    main()
