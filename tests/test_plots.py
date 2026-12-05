"""Task 2.6: plots are generated only from CSVs."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import plot_results  # noqa: E402


def _fake_csv(path, with_metrics=False):
    rows = []
    for F in (32, 64, 128):
        for m, t in [("csr32_binary", 2.0), ("csr32_values", 2.1), ("csr32_binary_prescale", 2.3),
                     ("cusparse_default", 1.0), ("cusparse_csr_alg2", 1.01),
                     ("cusparse_csr_alg1", 3.0), ("torch_sparse", 1.1), ("bitpacked", 1.95),
                     ("bitpacked_b24", 1.98), ("bitpacked_b32", 2.01)]:
            med = t * F / 32
            rows.append(dict(dataset="toy", method=m, F=F, n=1000, nnz=20000, median_ms=med,
                             p10_ms=med * 0.98, p90_ms=med * 1.02, reps=50, gpu="X",
                             git_commit="abc", peak_bw_gbs=131.7))
    df = pd.DataFrame(rows)
    if with_metrics:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
        from metrics import add_metrics

        df = add_metrics(df)
    df.to_csv(path, index=False)
    return path


@pytest.mark.parametrize("with_metrics", [False, True])
def test_plot_csv_writes_three_pngs(tmp_path, with_metrics):
    csv = _fake_csv(tmp_path / "spmm_toy_20261204-1200.csv", with_metrics)
    outs = plot_results.plot_csv(csv, tmp_path / "plots")
    kinds = ("time", "slowdown", "gbs", "compression", "bytes")
    assert [o.name for o in outs] == [f"spmm_toy_20261204-1200_{k}.png" for k in kinds]
    for o in outs:
        assert o.stat().st_size > 10_000 and o.read_bytes()[:4] == b"\x89PNG"


def test_prepare_folds_cusparse_to_best(tmp_path):
    df = pd.read_csv(_fake_csv(tmp_path / "spmm_toy_20261204-1200.csv"))
    d = plot_results.prepare(df)
    best = d[d.method == "cusparse_best"]
    assert len(best) == 3 and (best.best_alg == "default").all()
    assert not d.method.str.startswith("cusparse_csr").any()
    assert "csr32_binary_prescale" not in set(d.method)  # not a plotted series


def test_colors_are_fixed_per_entity_and_unique():
    colors = [c for c, _, _ in plot_results.SERIES.values()]
    markers = [m for _, m, _ in plot_results.SERIES.values()]
    assert len(set(colors)) == len(colors) and len(set(markers)) == len(markers)
    assert plot_results.SERIES["csr32_binary"][0] == "#257de0"  # slot 1 never moves


def test_select_latest_per_dataset(tmp_path):
    for name in ["spmm_arxiv_20261204-1827.csv", "spmm_arxiv_20261204-1837.csv",
                 "spmm_reddit_20261205-0900.csv", "other_arxiv_20261204-1837.csv"]:
        (tmp_path / name).write_text("x")
    (tmp_path / "reorder_arxiv_20261204-2200.csv").write_text("x")
    latest = plot_results.select_csvs([], False, tmp_path)
    assert [p.name for p in latest] == ["reorder_arxiv_20261204-2200.csv", "spmm_arxiv_20261204-1837.csv",
                                        "spmm_reddit_20261205-0900.csv"]
    assert len(plot_results.select_csvs([], True, tmp_path)) == 4


@pytest.mark.parametrize("v,expected", [(2.59, 2.0), (5.0, 5.0), (0.031, 0.02), (11.0, 10.0)])
def test_nice_below(v, expected):
    assert np.isclose(plot_results._nice_below(v), expected)


def test_plot_reorder(tmp_path):
    rows = []
    for order, loc in [("original", 0.33), ("degree", 0.18), ("bfs", 0.10), ("rcm", 0.13)]:
        for F in (16, 32):
            for m, t in [("csr32_binary", 2.0), ("bitpacked", 1.95), ("cusparse_default", 2.1)]:
                med = t * F / 16 * (0.7 if order == "bfs" else 1.0)
                rows.append(dict(dataset="toy", order=order, method=m, F=F, median_ms=med, reps=50,
                                 gpu="X", git_commit="abc", mean_dist_frac=loc, bandwidth=100))
    csv = tmp_path / "reorder_toy_20261204-1200.csv"
    pd.DataFrame(rows).to_csv(csv, index=False)
    outs = plot_results.plot_reorder(csv, tmp_path / "plots")
    assert [o.name for o in outs] == ["reorder_toy_20261204-1200_reorder.png", "reorder_toy_20261204-1200_locality.png"]
    assert all(o.stat().st_size > 10_000 for o in outs)


def test_plot_roofline(tmp_path):
    csv = _fake_csv(tmp_path / "spmm_toy_20261204-1200.csv")
    df = pd.read_csv(csv)
    df["sm_count"] = 20
    df.to_csv(csv, index=False)
    outs = plot_results.plot_roofline([csv], tmp_path / "plots")
    assert [o.name for o in outs] == ["roofline.png"] and outs[0].stat().st_size > 10_000
