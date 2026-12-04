"""Tasks 3.2 / 3.3: bit-packed SpMM and decode-only kernel (ADR-007)."""
import numpy as np
import pytest
import torch

from gnnspmm.formats.bitpacked import bits_for, encode
from gnnspmm.reference import adj_hat_arrays, adj_hat_csr, ref_spmm
from gnnspmm.spmm import (
    DeviceBitPacked,
    DeviceCSR,
    bitunpack,
    gcn_aggregate_bitpacked,
    gcn_aggregate_csr,
    spmm_bitpacked_binary,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _x(n, F, seed=0):
    return torch.randn(n, F, device="cuda", generator=torch.Generator("cuda").manual_seed(seed))


# ------------------------------------------------------------------ 3.3 decode-only
@pytest.mark.parametrize("b", list(range(1, 33)))
@pytest.mark.parametrize("count", [0, 1, 31, 32, 33, 1000, 100_003])
def test_bitunpack_exact(b, count):
    rng = np.random.default_rng(b * 7 + count)
    vals = rng.integers(0, 1 << b, count, dtype=np.int64)
    m = encode(np.array([0, count], np.int64), vals, n=None, b=b) if count else None
    if m is None:
        from gnnspmm.formats.bitpacked import BitPackedCSR, pack_bits

        m = BitPackedCSR(n=1, b=b, nnz=0, rowptr=np.array([0, 0]), words=pack_bits(vals, b))
    A = DeviceBitPacked.from_packed(m)
    out = bitunpack(A)
    assert out.dtype == torch.int32 and out.numel() == count
    # values >= 2^31 (b = 32) come back as the same 32 bits reinterpreted as int32
    np.testing.assert_array_equal(out.cpu().numpy().view(np.uint32), vals.astype(np.uint32))


def test_bitunpack_equals_col_on_graph(small_graph):
    from gnnspmm.norm import add_self_loops

    g = small_graph
    _, c = add_self_loops(g.rowptr, g.col, g.n)
    A = DeviceBitPacked.from_graph(g)
    np.testing.assert_array_equal(bitunpack(A).cpu().numpy(), c)


# ------------------------------------------------------------------ 3.2 SpMM
@pytest.mark.parametrize("force_scalar", [False, True])
@pytest.mark.parametrize("F", [1, 3, 4, 31, 32, 33, 64, 128, 129, 256, 602])
def test_bitpacked_vs_ref(small_graph, F, force_scalar):
    g = small_graph
    A = DeviceBitPacked.from_graph(g)
    assert A.b == bits_for(g.n)
    X = _x(g.n, F, seed=F)
    Y = gcn_aggregate_bitpacked(A, X, force_scalar=force_scalar)
    torch.testing.assert_close(Y, ref_spmm(adj_hat_csr(g), X), rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("b", [None, 12, 17, 18, 23, 24, 25, 31, 32])
def test_forced_widths_identical_to_csr(b):
    """Any width b >= ⌈log₂ n⌉ decodes the same indices: output equals CSR32 bit for bit
    (same kernel, same summation order)."""
    import graphs

    g = graphs.power_law(n=3000, avg_deg=10)  # n = 3000 -> 12 bits minimum
    A = DeviceBitPacked.from_graph(g, b=b)
    C = DeviceCSR.from_graph(g)
    X = _x(g.n, 64)
    assert torch.equal(gcn_aggregate_bitpacked(A, X), gcn_aggregate_csr(C, X))


@pytest.mark.parametrize("unroll", [1, 4, 8])
@pytest.mark.parametrize("group", [8, 16, 32])
def test_bitpacked_groups_unroll_identical_to_csr(group, unroll):
    import graphs

    g = graphs.power_law(n=1500, avg_deg=12, seed=group)
    A, C = DeviceBitPacked.from_graph(g), DeviceCSR.from_graph(g)
    X = _x(g.n, 40)
    assert torch.equal(gcn_aggregate_bitpacked(A, X, group=group, unroll=unroll),
                       gcn_aggregate_csr(C, X, group=group, unroll=unroll))


def test_bitpacked_empty_rows_pattern_of_A():
    import graphs

    g = graphs.with_isolated()
    A = DeviceBitPacked.from_graph(g, self_loops=False)
    X = _x(g.n, 20)
    Y = spmm_bitpacked_binary(A, X).cpu().numpy()
    D = np.zeros((g.n, g.n))
    D[np.repeat(np.arange(g.n), g.degrees()), g.col] = 1
    np.testing.assert_allclose(Y, D @ X.double().cpu().numpy(), rtol=1e-5, atol=1e-5)
    assert np.all(Y[g.degrees() == 0] == 0)


def test_bitpacked_hub(hub_graph):
    import scipy.sparse as sp

    g = hub_graph
    A = DeviceBitPacked.from_graph(g)
    X = _x(g.n, 32)
    rp, c, v = adj_hat_arrays(g)
    Y64 = sp.csr_matrix((v.astype(np.float64), c, rp), shape=(g.n, g.n)) @ X.double().cpu().numpy()
    np.testing.assert_allclose(gcn_aggregate_bitpacked(A, X).cpu().numpy(), Y64, rtol=1e-4, atol=1e-5)


def test_bitpacked_rejects_bad_inputs():
    import graphs
    from gnnspmm import ext

    A = DeviceBitPacked.from_graph(graphs.path())
    X = _x(A.n, 8)
    m = ext.spmm_bitpacked()
    with pytest.raises(RuntimeError, match="too short"):
        m.spmm_bitpacked(A.rowptr, A.words[:-1], A.b, A.nnz, X)  # padding removed
    with pytest.raises(RuntimeError, match="b must"):
        m.spmm_bitpacked(A.rowptr, A.words, 33, A.nnz, X)
    with pytest.raises(RuntimeError, match="int32"):
        m.spmm_bitpacked(A.rowptr, A.words.long(), A.b, A.nnz, X)
    with pytest.raises(RuntimeError, match="float32"):
        m.spmm_bitpacked(A.rowptr, A.words, A.b, A.nnz, X.double())
    with pytest.raises(ValueError):
        DeviceBitPacked.from_graph(graphs.path(), b=2)  # n = 10 needs 4 bits


@pytest.mark.slow
@pytest.mark.parametrize("name,Fs", [("arxiv", [1, 31, 32, 64, 128, 602]), ("reddit", [64])])
def test_bitpacked_datasets(name, Fs):
    from gnnspmm.data import load_dataset
    from gnnspmm.norm import add_self_loops

    g = load_dataset(name)
    A = DeviceBitPacked.from_graph(g)
    assert A.b == 18
    _, c = add_self_loops(g.rowptr, g.col, g.n)
    assert torch.equal(bitunpack(A).cpu(), torch.from_numpy(c))  # 3.3: exact decode
    R = adj_hat_csr(g)
    for F in Fs:
        X = _x(g.n, F)
        torch.testing.assert_close(gcn_aggregate_bitpacked(A, X), ref_spmm(R, X),
                                   rtol=1e-4, atol=1e-5)
