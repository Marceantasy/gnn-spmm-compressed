"""Benchmark harness (task 2.4, ADR-009).

* ``time_cuda``: per-repetition CUDA-event timing, warmup, median/p10/p90,
  optional L2 flush between repetitions (outside the timed region).
* ``write_csv``: ``results/<experiment>_<dataset>_<YYYYMMDD-HHMM>.csv`` with
  ``gnnspmm.envinfo.env_metadata()`` on every row (results are only reported
  from these CSVs).
"""

from __future__ import annotations

import datetime as _dt
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "results"


@dataclass
class Timing:
    median_ms: float
    p10_ms: float
    p90_ms: float
    mean_ms: float
    min_ms: float
    reps: int
    warmup: int  # warmup iterations actually run (>= requested, see min_warmup_ms)
    warmup_ms: float  # wall time spent warming up
    flush_l2: bool

    def as_dict(self) -> dict:
        return asdict(self)


class L2Flusher:
    """Writes a buffer of ``factor`` × L2 size, evicting previous data from L2."""

    def __init__(self, device="cuda", factor: int = 2):
        from gnnspmm.envinfo import gpu_info

        l2 = gpu_info().get("l2_bytes") or 1_572_864
        self.buf = torch.empty(factor * int(l2) // 4, dtype=torch.float32, device=device)

    def __call__(self):
        self.buf.fill_(1.0)


def time_cuda(fn: Callable[[], object], warmup: int = 10, reps: int = 50,
              flush_l2: bool = False, min_warmup_ms: float = 300.0) -> Timing:
    """Time ``fn()`` (which launches GPU work on the current stream).

    Warmup runs ``max(warmup iterations, enough iterations to last min_warmup_ms)``:
    after any idle gap (e.g. a correctness check) this laptop GPU drops its
    clocks, and 10 × 5 ms of warmup left a +25 % median; ≥ 200 ms fixes it
    (ADR-015). Each repetition is bracketed by its own pair of CUDA events; the
    optional L2 flush is enqueued *before* the start event, so it is not timed.
    """
    import math
    import time

    if warmup < 0 or reps < 1 or min_warmup_ms < 0:
        raise ValueError("warmup >= 0, reps >= 1 and min_warmup_ms >= 0")
    flusher = L2Flusher() if flush_l2 else None
    t0 = time.perf_counter()
    for _ in range(warmup):
        fn()
    done = warmup
    torch.cuda.synchronize()
    while (elapsed_ms := (time.perf_counter() - t0) * 1e3) < min_warmup_ms:
        if done == 0:
            extra = 1  # no estimate of the per-call time yet
        else:
            per_ms = max(elapsed_ms / done, 1e-3)
            extra = max(1, math.ceil((min_warmup_ms - elapsed_ms) / per_ms))
        for _ in range(extra):
            fn()
        done += extra
        torch.cuda.synchronize()
    warmup_ms = (time.perf_counter() - t0) * 1e3
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(reps)]
    for i in range(reps):
        if flusher is not None:
            flusher()
        starts[i].record()
        fn()
        ends[i].record()
    torch.cuda.synchronize()
    t = np.array([s.elapsed_time(e) for s, e in zip(starts, ends)], dtype=np.float64)
    return Timing(
        median_ms=float(np.median(t)),
        p10_ms=float(np.percentile(t, 10)),
        p90_ms=float(np.percentile(t, 90)),
        mean_ms=float(t.mean()),
        min_ms=float(t.min()),
        reps=reps,
        warmup=done,
        warmup_ms=warmup_ms,
        flush_l2=flush_l2,
    )


def warn_if_noisy(df, threshold: float = 0.10) -> list[str]:
    """Return (and print) rows whose p10–p90 spread exceeds ``threshold`` of the median.

    Short kernels (~0.1 ms) right after heavy runs showed 5× spreads (task 3.4);
    a noisy CSV should be re-run, not reported.
    """
    import sys

    spread = (df["p90_ms"] - df["p10_ms"]) / df["median_ms"]
    bad = [f"{r.method} F={getattr(r, 'F', '-')}: spread {sp:.0%}"
           for r, sp in zip(df.itertuples(), spread) if sp > threshold]
    for b in bad:
        print(f"WARNING noisy timing: {b}", file=sys.stderr)
    return bad


def results_path(experiment: str, dataset: str, out_dir: Path | None = None,
                 when: _dt.datetime | None = None) -> Path:
    when = when or _dt.datetime.now()
    out_dir = Path(out_dir) if out_dir is not None else RESULTS_DIR
    return out_dir / f"{experiment}_{dataset}_{when:%Y%m%d-%H%M}.csv"


def write_csv(rows: list[dict], experiment: str, dataset: str,
              out_dir: Path | None = None, transform=None, meta: dict | None = None,
              path: Path | None = None) -> Path:
    """Write rows + environment metadata (same on every row) to a new CSV.

    ``transform(df) -> df`` (optional) runs after the metadata is added, e.g.
    ``metrics.add_metrics`` (it reads ``peak_bw_gbs`` from the metadata).
    ``meta``: metadata captured when the run *started* (recommended for long runs);
    if omitted it is read now. ``path``: rewrite this file (incremental saving of a
    long run: call again with the growing row list and the path returned the first time).
    """
    import pandas as pd

    from gnnspmm.envinfo import env_metadata

    if not rows:
        raise ValueError("no rows to write")
    meta = env_metadata() if meta is None else meta
    stamp = _dt.datetime.now()
    df = pd.DataFrame(rows)
    for k, v in meta.items():
        if k not in df.columns:
            df[k] = v
    df["timestamp"] = stamp.isoformat(timespec="seconds")
    if transform is not None:
        df = transform(df)
    if path is None:
        path = results_path(experiment, dataset, out_dir, stamp)
        path.parent.mkdir(parents=True, exist_ok=True)
        if path.exists():  # two runs within the same minute: do not overwrite
            path = path.with_name(path.stem + f"-{stamp:%S}.csv")
    df.to_csv(path, index=False)
    return path
