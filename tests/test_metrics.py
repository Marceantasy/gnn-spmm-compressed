"""Task 2.5: byte and bandwidth model, checked by hand."""
import sys
from pathlib import Path

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))

import metrics  # noqa: E402


def _row(method, n=10, nnz=40, F=8, ms=1.0):
    return {"method": method, "n": n, "nnz": nnz, "F": F, "median_ms": ms}


def test_by_hand_csr32_binary():
    df = metrics.add_metrics(pd.DataFrame([_row("csr32_binary")]), peak_gbs=100.0)
    r = df.iloc[0]
    # rowptr 8·11 = 88, index 4·40 = 160, values 0, aux dinv 4·10 = 40, Y 10·8·4 = 320
    assert r.bytes_per_edge_index == 4.0
    assert r.bytes_per_edge_values == 0.0
    assert r.bytes_per_edge_rowptr == pytest.approx(88 / 40)
    assert r.bytes_per_edge_format == pytest.approx((88 + 160) / 40)
    assert r.traffic_min_bytes == 88 + 160 + 40 + 320 + 320  # X once
    assert r.traffic_gather_bytes == 88 + 160 + 40 + 40 * 8 * 4 + 320  # X row per edge
    assert r.gbs_gather == pytest.approx(r.traffic_gather_bytes / 1e-3 / 1e9)
    assert r.pct_peak_gather == pytest.approx(100 * r.gbs_gather / 100.0)


def test_by_hand_values_and_cusparse():
    df = metrics.add_metrics(pd.DataFrame([_row("csr32_values"), _row("cusparse_default"),
                                           _row("torch_sparse")]), peak_gbs=1.0)
    v, c, t = df.iloc[0], df.iloc[1], df.iloc[2]
    assert v.bytes_per_edge_values == 4.0 and v.bytes_per_edge_rowptr == pytest.approx(88 / 40)
    assert c.bytes_per_edge_rowptr == pytest.approx(44 / 40)  # int32 offsets
    assert c.traffic_min_bytes == 44 + 160 + 160 + 320 + 320
    assert t.traffic_min_bytes == c.traffic_min_bytes


def test_prescale_counts_extra_pass():
    df = metrics.add_metrics(pd.DataFrame([_row("csr32_binary"), _row("csr32_binary_prescale")]),
                             peak_gbs=1.0)
    diff = df.traffic_min_bytes[1] - df.traffic_min_bytes[0]
    assert diff == 2 * 10 * 8 * 4 + 4 * 10  # read X + write X⊙dinv + read dinv


def test_peak_from_metadata_and_unknown_method():
    df = pd.DataFrame([_row("csr32_binary")])
    df["peak_bw_gbs"] = 131.7
    out = metrics.add_metrics(df)
    assert out.pct_peak_min[0] == pytest.approx(100 * out.gbs_min[0] / 131.7)
    with pytest.raises(KeyError):
        metrics.add_metrics(pd.DataFrame([_row("nope")]))


def test_all_bench_methods_have_a_model():
    import bench_spmm

    df = pd.DataFrame([_row(m) for m in bench_spmm.ALL_METHODS])
    out = metrics.add_metrics(df, peak_gbs=1.0)
    assert (out.traffic_gather_bytes >= out.traffic_min_bytes).all()  # nnz >= n here
