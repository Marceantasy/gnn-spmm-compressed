"""Task 2.1: CSR32 warp-per-row kernel vs. the torch.sparse reference (ADR-009)."""
import numpy as np
import pytest
import torch

from gnnspmm.reference import adj_hat_arrays, adj_hat_csr, ref_spmm
from gnnspmm.spmm import DeviceCSR, gcn_aggregate_csr, spmm_csr_binary

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

FS = [1, 3, 4, 31, 32, 33, 64, 128, 129, 132, 256, 602]


def _x(n, F, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(n, F, device="cuda", generator=g)


def _pattern_dense(rowptr, col, n):
    D = np.zeros((n, n))
    rows = np.repeat(np.arange(n), np.diff(rowptr))
    D[rows, col] = 1.0
    return D


@pytest.mark.parametrize("force_scalar", [False, True])
@pytest.mark.parametrize("F", [1, 4, 33, 128, 132])
def test_binary_pattern_with_empty_rows(small_graph, F, force_scalar):
    """Raw pattern of A (no self-loops): exercises empty rows and degree-1 rows."""
    g = small_graph
    A = DeviceCSR.from_graph(g, self_loops=False)
    X = _x(g.n, F)
    Y = spmm_csr_binary(A, X, force_scalar=force_scalar)
    expected = _pattern_dense(g.rowptr, g.col, g.n) @ X.double().cpu().numpy()
    np.testing.assert_allclose(Y.cpu().numpy(), expected, rtol=1e-5, atol=1e-5)
    if g.nnz == 0 or (g.degrees() == 0).any():
        assert torch.all(Y[torch.from_numpy(g.degrees() == 0).cuda()] == 0)


@pytest.mark.parametrize("force_scalar", [False, True])
@pytest.mark.parametrize("F", FS)
def test_gcn_aggregate_vs_ref(small_graph, F, force_scalar):
    g = small_graph
    A = DeviceCSR.from_graph(g)
    X = _x(g.n, F, seed=F)
    Y = gcn_aggregate_csr(A, X, force_scalar=force_scalar)
    Yref = ref_spmm(adj_hat_csr(g), X)
    torch.testing.assert_close(Y, Yref, rtol=1e-5, atol=1e-6)


def test_row_scale():
    import graphs

    g = graphs.power_law(n=300)
    A = DeviceCSR.from_graph(g, self_loops=False)
    X = _x(g.n, 40)
    s = torch.rand(g.n, device="cuda")
    torch.testing.assert_close(spmm_csr_binary(A, X, s), s[:, None] * spmm_csr_binary(A, X))


def test_unaligned_x_falls_back_to_scalar():
    """X whose data pointer is not 16-byte aligned must still be correct (F % 4 == 0)."""
    import graphs

    g = graphs.power_law(n=500)
    A = DeviceCSR.from_graph(g)
    buf = _x(g.n * 64 + 1, 1).view(-1)
    X = buf[1:].view(g.n, 64)  # offset of 4 bytes
    assert X.is_contiguous() and X.data_ptr() % 16 != 0
    torch.testing.assert_close(gcn_aggregate_csr(A, X), ref_spmm(adj_hat_csr(g), X),
                               rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("F", [1, 32, 130])
def test_hub_row(hub_graph, F):
    """One row with 10⁵ neighbors: compare against float64 (real-data tolerances)."""
    import scipy.sparse as sp

    g = hub_graph
    A = DeviceCSR.from_graph(g)
    X = _x(g.n, F)
    Y = gcn_aggregate_csr(A, X).cpu().numpy()
    rp, c, v = adj_hat_arrays(g)
    Y64 = sp.csr_matrix((v.astype(np.float64), c, rp), shape=(g.n, g.n)) @ X.double().cpu().numpy()
    np.testing.assert_allclose(Y, Y64, rtol=1e-4, atol=1e-5)


def test_empty_feature_dim_and_no_rows():
    import graphs

    g = graphs.path()
    A = DeviceCSR.from_graph(g)
    assert gcn_aggregate_csr(A, _x(g.n, 0)).shape == (g.n, 0)
    A0 = DeviceCSR.from_arrays(np.zeros(1, np.int64), np.zeros(0, np.int32))
    assert spmm_csr_binary(A0, _x(0, 8)).shape == (0, 8)


def test_rejects_bad_inputs():
    import graphs

    g = graphs.path()
    A = DeviceCSR.from_graph(g)
    X = _x(g.n, 8)
    with pytest.raises(RuntimeError, match="float32"):
        spmm_csr_binary(A, X.double())
    with pytest.raises(RuntimeError, match="contiguous"):
        spmm_csr_binary(A, _x(g.n, 16)[:, ::2])
    with pytest.raises(RuntimeError, match="int32"):
        from gnnspmm import ext
        ext.spmm_csr().spmm_csr_binary(A.rowptr, A.col.long(), X)
    with pytest.raises(RuntimeError, match="CUDA"):
        spmm_csr_binary(A, X.cpu())
    with pytest.raises(RuntimeError, match="row_scale"):
        spmm_csr_binary(A, X, torch.ones(g.n + 1, device="cuda"))
    with pytest.raises(ValueError):
        DeviceCSR.from_arrays(np.array([0, 1]), np.array([5], np.int32))


@pytest.mark.slow
@pytest.mark.parametrize("F", [1, 31, 32, 64, 128, 602])
def test_arxiv(F):
    from gnnspmm.data import load_dataset

    g = load_dataset("arxiv")
    A = DeviceCSR.from_graph(g)
    X = _x(g.n, F)
    Y = gcn_aggregate_csr(A, X)
    Yref = ref_spmm(adj_hat_csr(g), X)
    torch.testing.assert_close(Y, Yref, rtol=1e-4, atol=1e-5)
    if F % 4 == 0:  # also the scalar path on real data
        torch.testing.assert_close(gcn_aggregate_csr(A, X, force_scalar=True), Yref,
                                   rtol=1e-4, atol=1e-5)


@pytest.mark.slow
def test_reddit_f64():
    """Rows up to 21 657 neighbors; binary and values variants on real data."""
    from gnnspmm.data import load_dataset

    g = load_dataset("reddit")
    X = _x(g.n, 64)
    A = DeviceCSR.from_graph(g, values=True)
    Y = gcn_aggregate_csr(A, X)
    Yv = gcn_aggregate_csr_values(A, X)
    del A
    Yref = ref_spmm(adj_hat_csr(g), X)
    torch.testing.assert_close(Y, Yref, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(Yv, Yref, rtol=1e-4, atol=1e-5)


# ---------------------------------------------------------------- task 2.2: explicit values
from gnnspmm.spmm import gcn_aggregate_csr_values, spmm_csr_values  # noqa: E402


@pytest.mark.parametrize("force_scalar", [False, True])
@pytest.mark.parametrize("F", FS)
def test_values_vs_ref(small_graph, F, force_scalar):
    g = small_graph
    A = DeviceCSR.from_graph(g, values=True)
    X = _x(g.n, F, seed=F)
    Y = gcn_aggregate_csr_values(A, X, force_scalar=force_scalar)
    torch.testing.assert_close(Y, ref_spmm(adj_hat_csr(g), X), rtol=1e-5, atol=1e-6)


def test_values_arbitrary_weights():
    """Not just Â: random weights (incl. negative and zero) on the pattern of A, empty rows."""
    import graphs

    g = graphs.with_isolated()
    A = DeviceCSR.from_graph(g, self_loops=False)
    w = torch.randn(A.nnz, device="cuda")
    w[0] = 0.0
    A.values = w
    X = _x(g.n, 37)
    rows = np.repeat(np.arange(g.n), g.degrees())
    D = np.zeros((g.n, g.n))
    D[rows, g.col] = w.double().cpu().numpy()
    np.testing.assert_allclose(spmm_csr_values(A, X).cpu().numpy(),
                               D @ X.double().cpu().numpy(), rtol=1e-5, atol=1e-6)


def test_values_and_binary_agree(hub_graph):
    """Both variants compute the same Â X (different rounding only)."""
    g = hub_graph
    A = DeviceCSR.from_graph(g, values=True)
    X = _x(g.n, 64)
    torch.testing.assert_close(gcn_aggregate_csr_values(A, X), gcn_aggregate_csr(A, X),
                               rtol=1e-4, atol=1e-5)


def test_values_rejects_bad_inputs():
    import graphs

    g = graphs.path()
    A = DeviceCSR.from_graph(g)
    X = _x(g.n, 8)
    with pytest.raises(ValueError, match="values=True"):
        spmm_csr_values(A, X)
    A.values = torch.ones(A.nnz + 1, device="cuda")
    with pytest.raises(RuntimeError, match="vals"):
        spmm_csr_values(A, X)
    A.values = torch.ones(A.nnz, device="cuda", dtype=torch.float64)
    with pytest.raises(RuntimeError, match="vals"):
        spmm_csr_values(A, X)
    with pytest.raises(ValueError):
        DeviceCSR.from_graph(g, self_loops=False, values=True)


@pytest.mark.slow
@pytest.mark.parametrize("F", [1, 31, 32, 64, 128, 602])
def test_values_arxiv(F):
    from gnnspmm.data import load_dataset

    g = load_dataset("arxiv")
    A = DeviceCSR.from_graph(g, values=True)
    X = _x(g.n, F)
    torch.testing.assert_close(gcn_aggregate_csr_values(A, X), ref_spmm(adj_hat_csr(g), X),
                               rtol=1e-4, atol=1e-5)



# ---------------------------------------------------------------- task 2.8: G lanes per row + ILP
@pytest.mark.parametrize("unroll", [1, 4, 8])
@pytest.mark.parametrize("group", [8, 16, 32])
@pytest.mark.parametrize("force_scalar", [False, True])
@pytest.mark.parametrize("F", [1, 5, 32, 33, 64, 100, 128, 260])
def test_groups_and_unroll_vs_ref(F, force_scalar, group, unroll):
    """Rows of very different lengths share a warp (power-law): the warp-uniform loop
    must predicate shorter rows correctly; plus remainders of every size vs U."""
    import graphs

    g = graphs.power_law(n=1500, avg_deg=12, seed=F)
    A = DeviceCSR.from_graph(g, values=True)
    X = _x(g.n, F, seed=group + unroll)
    Yref = ref_spmm(adj_hat_csr(g), X)
    Y = gcn_aggregate_csr(A, X, force_scalar=force_scalar, group=group, unroll=unroll)
    torch.testing.assert_close(Y, Yref, rtol=1e-5, atol=1e-6)
    Yv = gcn_aggregate_csr_values(A, X, force_scalar=force_scalar, group=group, unroll=unroll)
    torch.testing.assert_close(Yv, Yref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("group", [8, 16, 32])
@pytest.mark.parametrize("n", [1, 2, 3, 5, 7, 9, 33])
def test_groups_partial_last_warp_and_empty_rows(group, n):
    """n not a multiple of rows-per-warp (partial last warp) and empty rows (pattern of A)."""
    rng = np.random.default_rng(n)
    from gnnspmm.data import canonicalize_edges

    m = max(1, n // 2)
    rowptr, col, _ = canonicalize_edges(rng.integers(0, n, m), rng.integers(0, n, m), n)
    A = DeviceCSR.from_arrays(rowptr, col)
    X = _x(n, 12)
    expected = _pattern_dense(rowptr, col, n) @ X.double().cpu().numpy()
    for U in (1, 4, 8):
        Y = spmm_csr_binary(A, X, group=group, unroll=U)
        np.testing.assert_allclose(Y.cpu().numpy(), expected, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("group", [8, 16, 32])
def test_groups_hub(hub_graph, group):
    """10⁵-neighbor row next to degree-1 rows in the same warp."""
    A = DeviceCSR.from_graph(hub_graph)
    X = _x(A.n, 16)
    torch.testing.assert_close(gcn_aggregate_csr(A, X, group=group),
                               gcn_aggregate_csr(A, X, group=32, unroll=1), rtol=1e-4, atol=1e-5)


def test_group_and_unroll_validation():
    import graphs

    A = DeviceCSR.from_graph(graphs.path())
    X = _x(A.n, 8)
    with pytest.raises(RuntimeError, match="group"):
        spmm_csr_binary(A, X, group=12)
    with pytest.raises(RuntimeError, match="unroll"):
        spmm_csr_binary(A, X, unroll=3)
