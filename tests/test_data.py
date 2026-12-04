import numpy as np
import pytest

from gnnspmm.data import canonicalize_edges


def _check_canonical(rowptr, col, n):
    import scipy.sparse as sp

    assert rowptr.dtype == np.int64 and col.dtype == np.int32
    assert rowptr.shape == (n + 1,) and rowptr[0] == 0 and rowptr[-1] == col.size
    assert np.all(np.diff(rowptr) >= 0)
    rows = np.repeat(np.arange(n), np.diff(rowptr))
    # strictly increasing columns within each row => sorted and no duplicates
    same_row = rows[1:] == rows[:-1]
    assert np.all(col[1:][same_row] > col[:-1][same_row])
    assert not np.any(rows == col), "self-loop present"
    A = sp.csr_matrix((np.ones(col.size, np.int8), col, rowptr), shape=(n, n))
    assert (A != A.T).nnz == 0, "not symmetric"
    return A


def test_canonicalize_toy():
    # 0->1, 1->0 (already symmetric pair), 1->2 (one-way), dup 1->2, self-loop 3->3,
    # 4 isolated, 3->0 one-way
    src = np.array([0, 1, 1, 1, 3, 3])
    dst = np.array([1, 0, 2, 2, 3, 0])
    rowptr, col, st = canonicalize_edges(src, dst, 5)
    A = _check_canonical(rowptr, col, 5)
    dense = A.toarray()
    expected = np.zeros((5, 5), np.int8)
    for u, v in [(0, 1), (1, 2), (0, 3)]:
        expected[u, v] = expected[v, u] = 1
    np.testing.assert_array_equal(dense, expected)
    assert st == {
        "edges_in": 6,
        "self_loops": 1,
        "duplicates": 1,
        "directed_unique": 4,
        "symmetric_input": False,
        "nnz": 6,
    }


def test_canonicalize_symmetric_input_detected():
    src = np.array([0, 1, 2, 1])
    dst = np.array([1, 0, 1, 2])
    _, _, st = canonicalize_edges(src, dst, 3)
    assert st["symmetric_input"] and st["nnz"] == 4


def test_canonicalize_empty_and_isolated():
    rowptr, col, st = canonicalize_edges(np.array([], np.int64), np.array([], np.int64), 4)
    assert rowptr.tolist() == [0, 0, 0, 0, 0] and col.size == 0
    assert st["symmetric_input"]


def test_canonicalize_random_matches_scipy():
    import scipy.sparse as sp

    rng = np.random.default_rng(0)
    n, m = 500, 5000
    src, dst = rng.integers(0, n, m), rng.integers(0, n, m)
    rowptr, col, _ = canonicalize_edges(src, dst, n)
    A = _check_canonical(rowptr, col, n)
    B = sp.coo_matrix((np.ones(m), (src, dst)), shape=(n, n)).tocsr()
    B = ((B + B.T) > 0).astype(np.int8).tolil()
    B.setdiag(0)
    B = B.tocsr()
    B.eliminate_zeros()
    assert (A != B).nnz == 0


def test_canonicalize_rejects_out_of_range():
    with pytest.raises(ValueError):
        canonicalize_edges(np.array([0]), np.array([3]), 3)


@pytest.mark.slow
def test_load_arxiv():
    from gnnspmm.data import load_arxiv

    g = load_arxiv()
    assert g.n == 169_343
    _check_canonical(g.rowptr, g.col, g.n)
    assert {k: len(v) for k, v in g.split.items()} == {
        "train": 90_941,
        "valid": 29_799,
        "test": 48_603,
    }
    assert g.x.shape == (g.n, 128) and g.x.dtype == np.float32 and g.x.flags.c_contiguous
    assert g.y.shape == (g.n,) and g.y.min() == 0 and g.y.max() == 39
    assert g.stats["edges_in"] == 1_166_243
    assert not g.stats["symmetric_input"]
    assert g.nnz == 2_315_598  # = PyG ToUndirected on ogbn-arxiv


def test_cache_roundtrip(tmp_path, monkeypatch):
    from gnnspmm import data

    monkeypatch.setenv("GNNSPMM_DATA", str(tmp_path))
    rng = np.random.default_rng(1)
    n = 50
    rowptr, col, st = canonicalize_edges(rng.integers(0, n, 200), rng.integers(0, n, 200), n)
    g = data.Graph(
        name="toy", n=n, rowptr=rowptr, col=col,
        x=rng.standard_normal((n, 7)).astype(np.float32),
        y=rng.integers(0, 3, n),
        split={"train": np.arange(30), "valid": np.arange(30, 40), "test": np.arange(40, 50)},
        stats=st,
    )
    p = data.cache_path("toy")
    data.save_graph(g, p)
    g2 = data.read_graph(p)
    assert data.graph_digest(g) == data.graph_digest(g2)
    assert g2.stats == st and g2.name == "toy" and g2.n == n
    assert g2.col.dtype == np.int32 and g2.rowptr.dtype == np.int64


@pytest.mark.slow
def test_arxiv_cache_fast_and_identical():
    import time

    from gnnspmm import data

    g1 = data.load_dataset("arxiv", rebuild=True)
    t = time.perf_counter()
    g2 = data.load_dataset("arxiv")
    dt = time.perf_counter() - t
    assert data.graph_digest(g1) == data.graph_digest(g2)
    assert g2.stats == g1.stats
    assert dt < 2.0, f"cached load took {dt:.2f}s"


@pytest.mark.slow
def test_load_reddit():
    from gnnspmm.data import load_dataset

    g = load_dataset("reddit")
    assert g.n == 232_965 and g.nnz == 114_615_892  # = PyG Reddit edge_index
    assert {k: len(v) for k, v in g.split.items()} == {
        "train": 153_431,
        "valid": 23_831,
        "test": 55_703,
    }
    assert g.x.shape == (g.n, 602) and g.x.dtype == np.float32
    assert g.y.max() == 40
    s = g.stats  # ADR-005 findings
    assert s["symmetric_input"] and s["self_loops"] == 0 and s["duplicates"] == 0
    assert s["nonunit_weights"] == 0
    rows = np.repeat(np.arange(g.n, dtype=np.int32), g.degrees())
    same = rows[1:] == rows[:-1]
    assert np.all(g.col[1:][same] > g.col[:-1][same])
