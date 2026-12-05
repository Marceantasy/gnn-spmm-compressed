"""Tasks 5.1 / 5.2: reorderings (equivariance) and locality metrics."""
import numpy as np
import pytest
import torch

from gnnspmm.reference import adj_hat_csr, adj_hat_dense, ref_spmm
from gnnspmm.reorder import ORDERS, apply_permutation, locality, permutation, reorder


def _canonical(g):
    rows = np.repeat(np.arange(g.n), g.degrees())
    same = rows[1:] == rows[:-1]
    assert np.all(g.col[1:][same] > g.col[:-1][same])
    assert not np.any(rows == g.col)
    A = g.to_scipy()
    assert (A != A.T).nnz == 0


@pytest.mark.parametrize("order", ORDERS)
def test_permutation_is_valid(small_graph, order):
    g = small_graph
    perm = permutation(g, order)
    assert perm.dtype == np.int64 and np.array_equal(np.sort(perm), np.arange(g.n))


@pytest.mark.parametrize("order", ORDERS)
def test_reordered_graph_is_canonical_and_isomorphic(small_graph, order):
    g = small_graph
    h, perm = reorder(g, order)
    _canonical(h)
    assert h.nnz == g.nnz
    # P A Pᵀ: entry (i, j) of h equals entry (perm[i], perm[j]) of g
    Ag, Ah = g.to_scipy().toarray(), h.to_scipy().toarray()
    np.testing.assert_array_equal(Ah, Ag[np.ix_(perm, perm)])
    np.testing.assert_array_equal(h.x, g.x[perm])
    np.testing.assert_array_equal(h.y, g.y[perm])
    for k in g.split:  # same vertex sets, relabeled
        np.testing.assert_array_equal(np.sort(perm[h.split[k]]), np.sort(g.split[k]))


@pytest.mark.parametrize("order", ORDERS)
def test_spmm_equivariance(small_graph, order):
    """Â' X' == (Â X)[perm]: the result of the permuted graph is the permuted result."""
    g = small_graph
    h, perm = reorder(g, order)
    Y = ref_spmm(adj_hat_csr(g, device="cpu"), torch.from_numpy(g.x)).numpy()
    Yh = ref_spmm(adj_hat_csr(h, device="cpu"), torch.from_numpy(h.x)).numpy()
    np.testing.assert_allclose(Yh, Y[perm], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(adj_hat_dense(h), adj_hat_dense(g)[np.ix_(perm, perm)], rtol=1e-12)


def test_degree_order_puts_hubs_first():
    import graphs

    g = graphs.star(leaves=10)
    h, perm = reorder(g, "degree")
    assert perm[0] == 0 and h.degrees()[0] == 10


def test_rcm_reduces_bandwidth_of_shuffled_path():
    """A path relabeled at random has huge bandwidth; RCM must bring it back to 1."""
    import graphs

    g = graphs.path(n=200)
    rng = np.random.default_rng(0)
    shuffled = apply_permutation(g, rng.permutation(g.n), name="shuffled")
    assert locality(shuffled)["bandwidth"] > 50
    h, _ = reorder(shuffled, "rcm")
    assert locality(h)["bandwidth"] == 1
    hb, _ = reorder(shuffled, "bfs")
    assert locality(hb)["bandwidth"] <= 2


def test_bfs_covers_all_components():
    import graphs

    g = graphs.with_isolated()  # triangle, pendant pair, 3 isolated vertices
    perm = permutation(g, "bfs")
    assert np.array_equal(np.sort(perm), np.arange(g.n))


def test_locality_by_hand():
    import graphs

    g = graphs.path(n=5)  # edges (i, i±1): every |i - j| = 1
    loc = locality(g)
    assert loc["mean_dist"] == 1.0 and loc["bandwidth"] == 1 and loc["median_dist"] == 1.0
    assert locality(graphs.empty())["bandwidth"] == 0


def test_rejects_bad_permutation():
    import graphs

    g = graphs.path(n=4)
    with pytest.raises(ValueError):
        apply_permutation(g, np.array([0, 1, 1, 2]))
    with pytest.raises(ValueError):
        permutation(g, "random")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("backend", ["csr32", "bitpacked"])
@pytest.mark.parametrize("order", ["degree", "bfs", "rcm"])
def test_gcn_equivariance(order, backend):
    """GCN logits on the reordered graph == permuted logits on the original (task 5.1)."""
    import graphs
    from gnnspmm.models import GCN, Aggregator

    g = graphs.power_law(n=600, avg_deg=8, F=16)
    h, perm = reorder(g, order)
    torch.manual_seed(0)
    model = GCN(16, 32, 4, dropout=0.0).cuda().eval()
    with torch.no_grad():
        out_g = model(torch.from_numpy(g.x).cuda(), Aggregator(g, backend))
        out_h = model(torch.from_numpy(h.x).cuda(), Aggregator(h, backend))
    torch.testing.assert_close(out_h, out_g[torch.from_numpy(perm).cuda()], rtol=1e-4, atol=1e-5)



def test_cm_is_reversed_rcm_with_same_locality():
    import graphs

    g = graphs.power_law(n=500, avg_deg=6)
    p_rcm, p_cm = permutation(g, "rcm"), permutation(g, "cm")
    np.testing.assert_array_equal(p_cm, p_rcm[::-1])
    a, b = locality(reorder(g, "rcm")[0]), locality(reorder(g, "cm")[0])
    assert a["mean_dist"] == b["mean_dist"] and a["bandwidth"] == b["bandwidth"]
