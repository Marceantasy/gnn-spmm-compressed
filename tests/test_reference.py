import numpy as np
import pytest
import torch

from gnnspmm.data import Graph, canonicalize_edges
from gnnspmm.reference import adj_hat_csr, adj_hat_dense, ref_spmm

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _graph(src, dst, n, F=5, seed=0):
    rowptr, col, st = canonicalize_edges(np.asarray(src), np.asarray(dst), n)
    rng = np.random.default_rng(seed)
    return Graph("toy", n, rowptr, col, rng.standard_normal((n, F)).astype(np.float32),
                 np.zeros(n, np.int64), {}, st)


def test_dense_toy_by_hand():
    g = _graph([0, 1, 1], [1, 2, 3], 5)
    s8 = 1 / np.sqrt(8)
    expected = np.array([[.5, s8, 0, 0, 0], [s8, .25, s8, s8, 0], [0, s8, .5, 0, 0],
                         [0, s8, 0, .5, 0], [0, 0, 0, 0, 1]])
    np.testing.assert_allclose(adj_hat_dense(g), expected, rtol=1e-12)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=cuda)])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_ref_spmm_matches_dense(device, index_dtype):
    rng = np.random.default_rng(3)
    n = 200
    g = _graph(rng.integers(0, n, 1500), rng.integers(0, n, 1500), n, F=33)
    A = adj_hat_csr(g, device=device, index_dtype=index_dtype)
    X = torch.from_numpy(g.x).to(device)
    Y = ref_spmm(A, X).cpu().numpy()
    Yd = adj_hat_dense(g) @ g.x.astype(np.float64)
    np.testing.assert_allclose(Y, Yd, rtol=1e-6, atol=1e-6)


def test_ref_spmm_accepts_graph():
    g = _graph([0, 2], [1, 3], 4)
    Y = ref_spmm(g, torch.from_numpy(g.x)).numpy()
    np.testing.assert_allclose(Y, adj_hat_dense(g) @ g.x, rtol=1e-6, atol=1e-6)


@cuda
@pytest.mark.slow
def test_ref_spmm_arxiv_gpu():
    import scipy.sparse as sp

    from gnnspmm.data import load_dataset
    from gnnspmm.reference import adj_hat_arrays

    g = load_dataset("arxiv")
    A = adj_hat_csr(g, device="cuda")
    X = torch.from_numpy(g.x).cuda()
    Y = ref_spmm(A, X)
    assert Y.is_cuda and Y.shape == (g.n, 128)
    rp, c, v = adj_hat_arrays(g)
    Ys = sp.csr_matrix((v.astype(np.float64), c, rp), shape=(g.n, g.n)) @ g.x.astype(np.float64)
    np.testing.assert_allclose(Y.cpu().numpy(), Ys, rtol=1e-4, atol=1e-5)
