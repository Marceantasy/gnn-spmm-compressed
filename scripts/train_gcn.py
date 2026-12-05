#!/usr/bin/env python
"""Train the 2-layer GCN with each aggregation backend (tasks 4.3 / 4.4).

    python scripts/train_gcn.py --dataset arxiv --backends torch_sparse pyg csr32 bitpacked --seeds 0 1 2
    python scripts/train_gcn.py --dataset reddit --backends csr32 bitpacked torch_sparse --seeds 0

Full-batch training (Adam), model selection on the best validation accuracy,
report the test accuracy at that epoch. Backends:
  torch_sparse  torch.sparse.mm (native autograd)           — reference (arxiv; does not fit
                6 GB on Reddit: its backward transposes Â, +6.5 GB)
  torch_sparse_sym  torch.sparse.mm forward+backward, symmetric rule — reference on Reddit
  pyg           torch_geometric GCNConv on the same sparse Â — reference
  csr32         our CSR32 kernel + custom symmetric backward
  bitpacked     our bit-packed kernel + custom symmetric backward
Same seed => identical initial weights and dropout masks for torch_sparse, csr32 and
bitpacked (same GCN module); pyg's GCNConv draws its glorot init in a different RNG
order, so it starts from different weights of the same distribution.
Writes results/train_<dataset>_<YYYYMMDD-HHMM>.csv (one row per backend × seed)
with accuracies, median epoch time and peak GPU memory.
"""

from __future__ import annotations

import argparse
import gc
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "bench"))
from harness import write_csv  # noqa: E402

from gnnspmm.data import load_dataset  # noqa: E402
from gnnspmm.envinfo import env_metadata  # noqa: E402
from gnnspmm.models import GCN, Aggregator, PyGGCN  # noqa: E402

ALL_BACKENDS = ("torch_sparse", "torch_sparse_sym", "pyg", "csr32", "bitpacked")


def accuracy(logits, y, idx):
    return (logits[idx].argmax(1) == y[idx]).float().mean().item()


def run(g, X, y, split, backend, seed, args):
    torch.manual_seed(seed)
    np.random.seed(seed)
    n_cls = int(y.max().item()) + 1
    # Memory already held before this run (X, y, splits, CUDA context caches). Must stay
    # constant across runs: a growing value means a previous run leaked (task 4.4).
    mem_before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    if backend == "pyg":
        from gnnspmm.reference import adj_hat_csr

        adj = adj_hat_csr(g, device="cuda", index_dtype=torch.int64)
        model = PyGGCN(X.shape[1], args.hidden, n_cls, args.dropout).cuda()
        fwd = lambda: model(X, adj)  # noqa: E731
    else:
        agg = Aggregator(g, backend)
        model = GCN(X.shape[1], args.hidden, n_cls, args.dropout).cuda()
        fwd = lambda: model(X, agg)  # noqa: E731
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.wd)
    best_val, test_at_best, best_epoch = -1.0, 0.0, -1
    times = []
    for epoch in range(args.epochs):
        model.train()
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(fwd()[split["train"]], y[split["train"]])
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        model.eval()
        with torch.no_grad():
            logits = fwd()
        val = accuracy(logits, y, split["valid"])
        if val > best_val:
            best_val, test_at_best, best_epoch = val, accuracy(logits, y, split["test"]), epoch
        if args.verbose and epoch % 50 == 0:
            print(f"  {backend} seed={seed} epoch {epoch:4d} loss {loss.item():.4f} val {val:.4f}", flush=True)
    return {
        "backend": backend, "seed": seed, "epochs": args.epochs, "best_epoch": best_epoch,
        "val_acc": best_val, "test_acc": test_at_best, "final_loss": loss.item(),
        "epoch_ms_median": 1e3 * float(np.median(times[1:] if len(times) > 1 else times)),
        "max_mem_gb": torch.cuda.max_memory_allocated() / 1e9,
        "mem_before_gb": mem_before / 1e9,
        "max_mem_run_gb": (torch.cuda.max_memory_allocated() - mem_before) / 1e9,
        "hidden": args.hidden, "lr": args.lr, "dropout": args.dropout, "wd": args.wd,
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--backends", nargs="+", default=list(ALL_BACKENDS), choices=ALL_BACKENDS)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=500)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--dropout", type=float, default=0.5)
    ap.add_argument("--wd", type=float, default=0.0)
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    meta = env_metadata()
    g = load_dataset(args.dataset)
    X = torch.from_numpy(g.x).cuda()
    y = torch.from_numpy(g.y).cuda()
    split = {k: torch.from_numpy(v).cuda() for k, v in g.split.items()}
    rows = []
    path = None
    for seed in args.seeds:
        for backend in args.backends:
            r = run(g, X, y, split, backend, seed, args)
            rows.append({"dataset": args.dataset, **r})
            print(f"{args.dataset} {backend:12s} seed={seed} val {r['val_acc']:.4f} test {r['test_acc']:.4f} "
                  f"(epoch {r['best_epoch']}) {r['epoch_ms_median']:.1f} ms/epoch, peak {r['max_mem_gb']:.2f} GB "
                  f"(held before run {r['mem_before_gb']:.2f} GB)", flush=True)
            # Save after every run, so a later failure does not lose finished runs (task 4.4).
            path = write_csv(rows, "train", args.dataset, args.out_dir, meta=meta, path=path)
            gc.collect()  # belt and braces: Aggregator is cycle-free, but other objects may not be
            torch.cuda.empty_cache()
    print(f"wrote {path}")
    import pandas as pd

    df = pd.read_csv(path)
    summ = df.groupby("backend")[["test_acc", "val_acc", "epoch_ms_median", "max_mem_gb"]].agg(["mean", "std"])
    print(summ.round(4).to_string())
    return path


if __name__ == "__main__":
    main()
