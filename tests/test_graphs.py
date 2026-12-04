import numpy as np
import torch

from gnnspmm.reference import adj_hat_csr, adj_hat_dense, ref_spmm


def _canonical(g):
    rows = np.repeat(np.arange(g.n), g.degrees())
    same = rows[1:] == rows[:-1]
    assert np.all(g.col[1:][same] > g.col[:-1][same])
    assert not np.any(rows == g.col)
    A = g.to_scipy()
    assert (A != A.T).nnz == 0


def test_small_graphs_canonical_and_ref(small_graph):
    g = small_graph
    _canonical(g)
    Y = ref_spmm(g, torch.from_numpy(g.x)).numpy()
    np.testing.assert_allclose(Y, adj_hat_dense(g) @ g.x.astype(np.float64), rtol=1e-6, atol=1e-6)


def test_edge_cases_present():
    import graphs

    deg = graphs.with_isolated().degrees()
    assert (deg == 0).sum() == 3 and (deg == 1).sum() == 2
    assert graphs.empty().nnz == 0
    assert graphs.star().degrees().max() == 20
    pl = graphs.power_law().degrees()
    assert pl.max() > 10 * np.median(pl)  # heavy tail


def test_hub_graph(hub_graph):
    g = hub_graph
    _canonical(g)
    assert g.degrees()[0] >= 100_000
    A = adj_hat_csr(g, device="cpu")
    X = torch.from_numpy(g.x)
    Y = ref_spmm(A, X)
    # row 0 of Â X computed independently: dinv0 * sum_j dinv_j x_j over N(0) ∪ {0}
    rp = np.asarray(A.crow_indices()[:2])
    cols = np.asarray(A.col_indices()[rp[0]:rp[1]])
    vals = np.asarray(A.values()[rp[0]:rp[1]], dtype=np.float64)
    np.testing.assert_allclose(Y[0].numpy(), vals @ g.x[cols].astype(np.float64), rtol=1e-5, atol=1e-6)
