import numpy as np
import pytest

from gnnspmm.data import canonicalize_edges
from gnnspmm.norm import add_self_loops, gcn_dinv, normalized_values

S8 = 1 / np.sqrt(8)


def _toy():
    # edges 0-1, 1-2, 1-3; node 4 isolated
    return canonicalize_edges(np.array([0, 1, 1]), np.array([1, 2, 3]), 5)


def test_add_self_loops_toy():
    rowptr, col, _ = _toy()
    rp, c = add_self_loops(rowptr, col, 5)
    assert rp.dtype == np.int64 and c.dtype == np.int32
    assert rp.tolist() == [0, 2, 6, 8, 10, 11]
    assert c.tolist() == [0, 1, 0, 1, 2, 3, 1, 2, 1, 3, 4]


def test_normalization_by_hand():
    # deg(A+I) = [2, 4, 2, 2, 1]; Â[i,j] = 1/sqrt(d_i d_j), worked out by hand.
    expected = np.array(
        [
            [1 / 2, S8, 0, 0, 0],
            [S8, 1 / 4, S8, S8, 0],
            [0, S8, 1 / 2, 0, 0],
            [0, S8, 0, 1 / 2, 0],
            [0, 0, 0, 0, 1],
        ]
    )
    rowptr, col, _ = _toy()
    rp, c = add_self_loops(rowptr, col, 5)
    dinv = gcn_dinv(rp)
    assert dinv.dtype == np.float32
    np.testing.assert_allclose(dinv, [1 / np.sqrt(2), 1 / 2, 1 / np.sqrt(2), 1 / np.sqrt(2), 1], rtol=1e-7)
    vals = normalized_values(rp, c, dinv)
    dense = np.zeros((5, 5))
    rows = np.repeat(np.arange(5), np.diff(rp))
    dense[rows, c] = vals
    np.testing.assert_allclose(dense, expected, rtol=1e-6, atol=0)


def test_add_self_loops_random_matches_scipy():
    import scipy.sparse as sp

    rng = np.random.default_rng(0)
    n = 300
    rowptr, col, _ = canonicalize_edges(rng.integers(0, n, 3000), rng.integers(0, n, 3000), n)
    rp, c = add_self_loops(rowptr, col, n)
    A = sp.csr_matrix((np.ones(col.size), col, rowptr), shape=(n, n)) + sp.eye(n, format="csr")
    A.sort_indices()
    np.testing.assert_array_equal(rp, A.indptr)
    np.testing.assert_array_equal(c, A.indices)


def test_add_self_loops_rejects_existing_loop():
    with pytest.raises(ValueError):
        add_self_loops(np.array([0, 1, 1]), np.array([0], np.int32), 2)
