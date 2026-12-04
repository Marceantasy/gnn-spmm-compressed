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
    warmup: int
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


def gpu_spinup(seconds: float = 1.0, device="cuda") -> float:
    """Keep the GPU busy for ~``seconds`` so clocks leave idle (P8, ~210 MHz on this laptop).

    Count-based warmup alone is not enough: 10 × 5 ms = 50 ms left the first
    configuration of a run with a 21 % p10–p90 spread (ADR-015). Returns the
    seconds actually spent.
    """
    import time

    a = torch.randn(2048, 2048, device=device)
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < seconds:
        for _ in range(10):
            a = a @ a
            a.div_(a.abs().amax() + 1e-6)
        torch.cuda.synchronize()
    return time.perf_counter() - t0


def time_cuda(fn: Callable[[], object], warmup: int = 10, reps: int = 50,
              flush_l2: bool = False) -> Timing:
    """Time ``fn()`` (which launches GPU work on the current stream).

    Each repetition is bracketed by its own pair of CUDA events; the optional L2
    flush is enqueued *before* the start event, so it is not timed.
    """
    if warmup < 0 or reps < 1:
        raise ValueError("warmup >= 0 and reps >= 1")
    flusher = L2Flusher() if flush_l2 else None
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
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
        warmup=warmup,
        flush_l2=flush_l2,
    )


def results_path(experiment: str, dataset: str, out_dir: Path | None = None,
                 when: _dt.datetime | None = None) -> Path:
    when = when or _dt.datetime.now()
    out_dir = Path(out_dir) if out_dir is not None else RESULTS_DIR
    return out_dir / f"{experiment}_{dataset}_{when:%Y%m%d-%H%M}.csv"


def write_csv(rows: list[dict], experiment: str, dataset: str,
              out_dir: Path | None = None, transform=None) -> Path:
    """Write rows + environment metadata (same on every row) to a new CSV.

    ``transform(df) -> df`` (optional) runs after the metadata is added, e.g.
    ``metrics.add_metrics`` (it reads ``peak_bw_gbs`` from the metadata).
    """
    import pandas as pd

    from gnnspmm.envinfo import env_metadata

    if not rows:
        raise ValueError("no rows to write")
    meta = env_metadata()
    stamp = _dt.datetime.now()
    df = pd.DataFrame(rows)
    for k, v in meta.items():
        if k not in df.columns:
            df[k] = v
    df["timestamp"] = stamp.isoformat(timespec="seconds")
    if transform is not None:
        df = transform(df)
    path = results_path(experiment, dataset, out_dir, stamp)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():  # two runs within the same minute: do not overwrite
        path = path.with_name(path.stem + f"-{stamp:%S}.csv")
    df.to_csv(path, index=False)
    return path
