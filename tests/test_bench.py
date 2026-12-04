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

    t = harness.time_cuda(fn, warmup=3, reps=7, flush_l2=flush, min_warmup_ms=0)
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
def test_time_cuda_min_warmup_time():
    x = torch.randn(1 << 20, device="cuda")
    calls = []

    def fn():
        calls.append(1)
        x.mul_(1.0)

    t = harness.time_cuda(fn, warmup=2, reps=5, min_warmup_ms=100)
    assert t.warmup_ms >= 100 and t.warmup > 2
    assert len(calls) == t.warmup + 5
    t0 = harness.time_cuda(fn, warmup=4, reps=5, min_warmup_ms=0)
    assert t0.warmup == 4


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

    path = bench_spmm.main(["--dataset", "arxiv", "--feat", "32", "--warmup", "2", "--reps", "3", "--min-warmup-ms", "20",
                            "--out-dir", str(tmp_path)])
    df = pd.read_csv(path)
    assert set(df["method"]) == set(bench_spmm.DEFAULT_METHODS)
    assert "cusparse_csr_alg1" not in set(df["method"])
    assert (df["median_ms"] > 0).all() and (df["F"] == 32).all()
    for col in ["bytes_per_edge_index", "bytes_per_edge_values", "bytes_per_edge_format",
                "traffic_min_bytes", "traffic_gather_bytes", "gbs_min", "gbs_gather",
                "pct_peak_min", "pct_peak_gather"]:
        assert col in df.columns and df[col].notna().all()


@cuda
def test_write_csv_uses_given_metadata(tmp_path):
    p = harness.write_csv([{"method": "a", "median_ms": 1.0}], "spmm", "toy", tmp_path,
                          meta={"git_commit": "start123", "gpu": "G"})
    df = pd.read_csv(p)
    assert df.git_commit[0] == "start123" and df.gpu[0] == "G"


@cuda
@pytest.mark.slow
def test_bench_ablation_arxiv_smoke(tmp_path):
    import bench_ablation_csr

    path = bench_ablation_csr.main(["--dataset", "arxiv", "--feat", "32", "--warmup", "1",
                                    "--reps", "2", "--min-warmup-ms", "0", "--out-dir", str(tmp_path)])
    df = pd.read_csv(path)
    ours = df[df.method == "csr32_binary"]
    assert len(ours) == 9 and set(ours.group) == {8, 16, 32} and set(ours.unroll) == {1, 4, 8}
    assert "gbs_gather" in df.columns


def test_warn_if_noisy():
    df = pd.DataFrame({"method": ["a", "b"], "F": [8, 8], "median_ms": [1.0, 1.0],
                       "p10_ms": [0.99, 0.5], "p90_ms": [1.01, 2.0]})
    assert harness.warn_if_noisy(df) == ["b F=8: spread 150%"]
