"""Task 2.4: benchmark harness."""
import sys
from pathlib import Path

import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import harness  # noqa: E402

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@pytest.mark.parametrize("flush", [False, True])
def test_time_cuda_basic(flush):
    x = torch.randn(1 << 20, device="cuda")
    calls = []

    def fn():
        calls.append(1)
        x.mul_(1.0)

    t = harness.time_cuda(fn, warmup=3, reps=7, flush_l2=flush)
    assert len(calls) == 10
    assert 0 < t.min_ms <= t.p10_ms <= t.median_ms <= t.p90_ms
    assert t.reps == 7 and t.warmup == 3 and t.flush_l2 == flush


@cuda
def test_time_cuda_scales_with_work():
    a = torch.randn(1 << 16, device="cuda")
    b = torch.randn(1 << 24, device="cuda")
    ta = harness.time_cuda(lambda: a.mul_(1.0), warmup=3, reps=20)
    tb = harness.time_cuda(lambda: b.mul_(1.0), warmup=3, reps=20)
    assert tb.median_ms > 5 * ta.median_ms


@cuda
def test_gpu_spinup_duration():
    spent = harness.gpu_spinup(0.2)
    assert 0.2 <= spent < 2.0


@cuda
def test_time_cuda_rejects_bad_args():
    with pytest.raises(ValueError):
        harness.time_cuda(lambda: None, reps=0)


def test_results_path_naming(tmp_path):
    import datetime as dt

    p = harness.results_path("spmm", "arxiv", tmp_path, dt.datetime(2026, 12, 4, 18, 5))
    assert p == tmp_path / "spmm_arxiv_20261204-1805.csv"


@cuda
def test_write_csv_has_metadata(tmp_path):
    rows = [{"method": "a", "median_ms": 1.0}, {"method": "b", "median_ms": 2.0}]
    p1 = harness.write_csv(rows, "spmm", "toy", tmp_path)
    p2 = harness.write_csv(rows, "spmm", "toy", tmp_path)  # same minute: must not overwrite
    assert p1 != p2 and p1.exists() and p2.exists()
    df = pd.read_csv(p1)
    for col in ["gpu", "compute_capability", "l2_bytes", "peak_bw_gbs", "torch", "git_commit",
                "timestamp"]:
        assert col in df.columns
    assert df["method"].tolist() == ["a", "b"]


@cuda
@pytest.mark.slow
def test_bench_spmm_arxiv_smoke(tmp_path):
    import bench_spmm

    path = bench_spmm.main(["--dataset", "arxiv", "--feat", "32", "--warmup", "2", "--reps", "3", "--spinup-s", "0.1",
                            "--out-dir", str(tmp_path)])
    df = pd.read_csv(path)
    assert set(df["method"]) == set(bench_spmm.ALL_METHODS)
    assert (df["median_ms"] > 0).all() and (df["F"] == 32).all()
    for col in ["bytes_per_edge_index", "bytes_per_edge_values", "bytes_per_edge_format",
                "traffic_min_bytes", "traffic_gather_bytes", "gbs_min", "gbs_gather",
                "pct_peak_min", "pct_peak_gather"]:
        assert col in df.columns and df[col].notna().all()
