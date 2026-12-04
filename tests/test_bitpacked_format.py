"""Task 3.1: CPU bit-packing (ADR-007), checked against an obviously-correct reference."""
import numpy as np
import pytest

from gnnspmm.formats.bitpacked import (
    BitPackedCSR,
    bits_for,
    decode,
    encode,
    encode_graph,
    num_words,
    pack_bits,
    unpack_bits,
)


def ref_pack(values, b):
    """Reference: one Python big integer as the LSB-first bit stream."""
    stream = 0
    for k, v in enumerate(int(x) for x in values):
        stream |= v << (k * b)
    n_words = num_words(len(values), b)
    return np.array([(stream >> (32 * i)) & 0xFFFFFFFF for i in range(n_words)], dtype=np.uint32)


def ref_get(words, b, k):
    """Reference decoder exactly as ADR-007 writes it (two 32-bit loads + shift + mask)."""
    q, s = (k * b) >> 5, (k * b) & 31
    v = ((int(words[q + 1]) << 32) | int(words[q])) >> s
    return v & ((1 << b) - 1)


@pytest.mark.parametrize("b", list(range(1, 33)))
@pytest.mark.parametrize("count", [0, 1, 2, 31, 32, 33, 64, 95, 1000])
def test_roundtrip_matches_reference(b, count):
    rng = np.random.default_rng(b * 1000 + count)
    vals = rng.integers(0, 1 << b, count, dtype=np.int64)
    w = pack_bits(vals, b)
    assert w.dtype == np.uint32 and w.size == num_words(count, b)
    np.testing.assert_array_equal(w, ref_pack(vals, b))
    assert w[-1] == 0 and w[-2] == 0  # 2 padding words
    np.testing.assert_array_equal(unpack_bits(w, b, count), vals)
    for k in range(count):  # the formula the GPU kernel will use
        assert ref_get(w, b, k) == vals[k]


@pytest.mark.parametrize("b", list(range(1, 33)))
def test_all_ones_and_zeros(b):
    """Max values set every bit: any shift/mask error shows up."""
    vals = np.full(100, (1 << b) - 1, dtype=np.int64)
    w = pack_bits(vals, b)
    np.testing.assert_array_equal(unpack_bits(w, b, 100), vals)
    full_words = (100 * b) // 32
    assert np.all(w[:full_words] == 0xFFFFFFFF)
    z = pack_bits(np.zeros(77, np.int64), b)
    assert not z.any()


def test_hand_example_b3():
    # values 1..7, 0 at 3 bits each, LSB-first: 0b000_111_110_101_100_011_010_001
    vals = [1, 2, 3, 4, 5, 6, 7, 0]
    w = pack_bits(vals, 3)
    assert w[0] == 0b000_111_110_101_100_011_010_001
    assert w.size == 1 + 2


def test_word_boundary_crossing_b18():
    """b=18: index 1 occupies bits 18..35 and spans words 0 and 1."""
    vals = np.array([0, (1 << 18) - 1, 5], dtype=np.int64)
    w = pack_bits(vals, 18)
    assert w[0] == (((1 << 14) - 1) << 18)  # low 14 bits of index 1 at the top of word 0
    assert w[1] & 0xF == 0xF  # its high 4 bits at the bottom of word 1
    np.testing.assert_array_equal(unpack_bits(w, 18, 3), vals)


@pytest.mark.parametrize("n,b", [(1, 1), (2, 1), (3, 2), (4, 2), (5, 3), (2**18, 18), (2**18 + 1, 19),
                                 (169_343, 18), (232_965, 18), (2**31, 31)])
def test_bits_for(n, b):
    assert bits_for(n) == b


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        pack_bits([8], 3)
    with pytest.raises(ValueError):
        pack_bits([-1], 3)
    with pytest.raises(ValueError):
        pack_bits([1], 0)
    with pytest.raises(ValueError):
        pack_bits([1], 33)
    with pytest.raises(ValueError):
        unpack_bits(np.zeros(1, np.uint32), 18, 10)
    with pytest.raises(ValueError):
        bits_for(0)


def test_encode_decode_small_graphs(small_graph):
    from gnnspmm.norm import add_self_loops

    g = small_graph
    m = encode_graph(g)
    assert isinstance(m, BitPackedCSR) and m.b == bits_for(g.n)
    rp, c = add_self_loops(g.rowptr, g.col, g.n)
    rp2, c2 = decode(m)
    np.testing.assert_array_equal(rp2, rp)
    np.testing.assert_array_equal(c2, c)
    assert c2.dtype == np.int32 and m.nnz == c.size
    m0 = encode_graph(g, self_loops=False)
    np.testing.assert_array_equal(decode(m0)[1], g.col)


def test_encode_hub(hub_graph):
    from gnnspmm.norm import add_self_loops

    g = hub_graph
    m = encode_graph(g)
    assert m.b == 17  # n = 100 051 -> 17 bits
    _, c = add_self_loops(g.rowptr, g.col, g.n)
    np.testing.assert_array_equal(decode(m)[1], c)


@pytest.mark.slow
@pytest.mark.parametrize("name", ["arxiv", "reddit"])
def test_encode_datasets(name):
    import time

    from gnnspmm.data import load_dataset
    from gnnspmm.norm import add_self_loops

    g = load_dataset(name)
    rp, c = add_self_loops(g.rowptr, g.col, g.n)
    t = time.perf_counter()
    m = encode(rp, c, g.n)
    dt = time.perf_counter() - t
    assert m.b == 18
    assert m.words.size == num_words(c.size, 18)
    np.testing.assert_array_equal(unpack_bits(m.words, 18, m.nnz), c)
    # 18/32 of the int32 index bytes (+ 8 bytes of padding)
    assert m.index_bytes == pytest.approx(c.nbytes * 18 / 32, abs=12)
    print(f"{name}: encode {dt:.2f}s, {m.index_bytes / 2**20:.1f} MiB vs {c.nbytes / 2**20:.1f} MiB int32")
