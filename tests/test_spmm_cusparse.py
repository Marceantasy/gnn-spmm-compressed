"""Task 2.3: cuSPARSE SpMM baseline vs. the torch.sparse reference (ADR-009)."""
import numpy as np
import pytest
import torch

from gnnspmm.reference import adj_hat_csr, ref_spmm
from gnnspmm.spmm import CUSPARSE_ALGS, DeviceCSR, gcn_aggregate_cusparse

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

ALGS = sorted(CUSPARSE_ALGS)


def _x(n, F, seed=0):
    return torch.randn(n, F, device="cuda", generator=torch.Generator("cuda").manual_seed(seed))


@pytest.mark.parametrize("alg", ALGS)
@pytest.mark.parametrize("F", [1, 3, 32, 33, 128, 602])
def test_cusparse_vs_ref(small_graph, F, alg):
    g = small_graph
    A = DeviceCSR.from_graph(g, values=True)
    X = _x(g.n, F, seed=F)
    torch.testing.assert_close(gcn_aggregate_cusparse(A, X, alg), ref_spmm(adj_hat_csr(g), X),
                               rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("alg", ALGS)
def test_cusparse_empty_rows(alg):
    """Pattern of A with isolated nodes (empty rows) and arbitrary weights: Y must be 0 there."""
    import graphs

    g = graphs.with_isolated()
    A = DeviceCSR.from_graph(g, self_loops=False)
    A.values = torch.randn(A.nnz, device="cuda")
    X = _x(g.n, 16)
    Y = gcn_aggregate_cusparse(A, X, alg)
    rows = np.repeat(np.arange(g.n), g.degrees())
    D = np.zeros((g.n, g.n))
    D[rows, g.col] = A.values.double().cpu().numpy()
    np.testing.assert_allclose(Y.cpu().numpy(), D @ X.double().cpu().numpy(), rtol=1e-5, atol=1e-6)
    assert torch.all(Y[torch.from_numpy(g.degrees() == 0).cuda()] == 0)


def test_cusparse_no_edges_and_no_features():
    import graphs

    g = graphs.empty()
    A = DeviceCSR.from_graph(g, self_loops=False)
    A.values = torch.zeros(0, device="cuda")
    assert torch.all(gcn_aggregate_cusparse(A, _x(g.n, 8)) == 0)
    A = DeviceCSR.from_graph(graphs.path(), values=True)
    assert gcn_aggregate_cusparse(A, _x(A.n, 0)).shape == (A.n, 0)


@pytest.mark.parametrize("alg", ALGS)
def test_cusparse_hub(hub_graph, alg):
    from gnnspmm.spmm import gcn_aggregate_csr_values

    A = DeviceCSR.from_graph(hub_graph, values=True)
    X = _x(A.n, 64)
    torch.testing.assert_close(gcn_aggregate_cusparse(A, X, alg), gcn_aggregate_csr_values(A, X),
                               rtol=1e-4, atol=1e-5)


def test_rowptr32_cached():
    import graphs

    A = DeviceCSR.from_graph(graphs.path(), values=True)
    r = A.rowptr32
    assert r.dtype == torch.int32 and r is A.rowptr32
    assert torch.equal(r.long(), A.rowptr)


def test_cusparse_rejects_bad_inputs():
    import graphs
    from gnnspmm import ext

    A = DeviceCSR.from_graph(graphs.path(), values=True)
    X = _x(A.n, 8)
    m = ext.spmm_cusparse()
    with pytest.raises(RuntimeError, match="int32"):
        m.spmm_cusparse(A.rowptr, A.col, A.values, X, 0)  # int64 rowptr
    with pytest.raises(RuntimeError, match="alg"):
        m.spmm_cusparse(A.rowptr32, A.col, A.values, X, 7)
    with pytest.raises(RuntimeError, match="contiguous"):
        m.spmm_cusparse(A.rowptr32, A.col, A.values, _x(A.n, 16)[:, ::2], 0)
    with pytest.raises(ValueError, match="values=True"):
        gcn_aggregate_cusparse(DeviceCSR.from_graph(graphs.path()), X)


@pytest.mark.slow
@pytest.mark.parametrize("F", [1, 31, 32, 64, 128, 602])
def test_cusparse_arxiv(F):
    from gnnspmm.data import load_dataset

    g = load_dataset("arxiv")
    A = DeviceCSR.from_graph(g, values=True)
    X = _x(g.n, F)
    Yref = ref_spmm(adj_hat_csr(g), X)
    for alg in ALGS:
        torch.testing.assert_close(gcn_aggregate_cusparse(A, X, alg), Yref, rtol=1e-4, atol=1e-5,
                                   msg=lambda m: f"alg={alg}: {m}")


@pytest.mark.slow
def test_cusparse_reddit_f64():
    from gnnspmm.data import load_dataset
    from gnnspmm.spmm import gcn_aggregate_csr_values

    g = load_dataset("reddit")
    A = DeviceCSR.from_graph(g, values=True)
    X = _x(g.n, 64)
    Yours = gcn_aggregate_csr_values(A, X)
    for alg in ALGS:
        torch.testing.assert_close(gcn_aggregate_cusparse(A, X, alg), Yours, rtol=1e-4, atol=1e-5,
                                   msg=lambda m: f"alg={alg}: {m}")
