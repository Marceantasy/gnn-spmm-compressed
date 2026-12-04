"""Bit-packed CSR column indices (task 3.1, ADR-007).

Format
------
* ``b = max(1, (n-1).bit_length())`` bits per index (18 for arxiv and Reddit).
* One global LSB-first bit stream in little-endian ``uint32`` words: index k
  occupies bits ``[k·b, k·b + b)``.
* ``rowptr`` is unchanged (int64 offsets in *edges*); row i starts at bit ``rowptr[i]·b``.
* The word array is padded with **2 zero words**, so a decoder may always read
  ``w[q]`` and ``w[q+1]`` (two 32-bit loads; no 64-bit alignment is guaranteed).

Implementation note
-------------------
32 consecutive indices occupy exactly ``b`` words, and within such a block
the (word, shift) of position j is the same for every block. Packing is then
32 vectorized integer ops over all blocks (exact, no float accumulation, no
``np.add.at``); unpacking is the mirror image.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

PAD_WORDS = 2


def bits_for(n: int) -> int:
    """Bits per index for column ids in ``[0, n)``: ``max(1, ⌈log₂ n⌉)``."""
    if n < 1:
        raise ValueError("n must be >= 1")
    return max(1, int(n - 1).bit_length())


def num_words(count: int, b: int) -> int:
    """Words holding ``count`` b-bit values, *including* the 2 padding words."""
    return (count * b + 31) // 32 + PAD_WORDS


def _check_b(b: int) -> None:
    if not 1 <= b <= 32:
        raise ValueError("b must be in [1, 32]")


def _block_layout(b: int):
    """For position j in a 32-value block: word offset q_j and shift s_j (both length 32)."""
    bitpos = np.arange(32, dtype=np.int64) * b
    return bitpos >> 5, bitpos & 31


def pack_bits(values, b: int) -> np.ndarray:
    """Pack non-negative integers ``< 2**b`` into the ADR-007 stream (uint32, +2 pad words)."""
    _check_b(b)
    v = np.asarray(values)
    if v.ndim != 1:
        raise ValueError("values must be 1-D")
    count = int(v.size)
    if count and (v.min() < 0 or int(v.max()) >= (1 << b)):
        raise ValueError(f"values must lie in [0, 2**{b})")
    nblocks = (count + 31) // 32
    padded = np.zeros(nblocks * 32, dtype=np.uint64)
    padded[:count] = v
    blocks = padded.reshape(nblocks, 32)
    del padded
    # b words per block, plus one spill column (always 0 at the end: see module note).
    out = np.zeros((nblocks, b + 1), dtype=np.uint64)
    q, s = _block_layout(b)
    for j in range(32):
        shifted = blocks[:, j] << np.uint64(s[j])  # < 2**63 since s + b <= 63
        out[:, q[j]] |= shifted & np.uint64(0xFFFFFFFF)
        out[:, q[j] + 1] |= shifted >> np.uint64(32)
    assert not out[:, b].any()  # a block's bits never spill past its b words
    words = out[:, :b].astype(np.uint32).reshape(-1)
    n_data = (count * b + 31) // 32
    res = np.zeros(n_data + PAD_WORDS, dtype=np.uint32)
    res[:n_data] = words[:n_data]  # trailing words of the last block are zero anyway
    return res


def unpack_bits(words, b: int, count: int) -> np.ndarray:
    """Inverse of :func:`pack_bits`: the first ``count`` values as int64."""
    _check_b(b)
    w = np.asarray(words, dtype=np.uint32)
    if w.ndim != 1 or w.size < (count * b + 31) // 32:
        raise ValueError("word array too short for count values")
    nblocks = (count + 31) // 32
    full = np.zeros(nblocks * b + 1, dtype=np.uint64)  # +1: spill word for the last position
    m = min(w.size, nblocks * b)
    full[:m] = w[:m]
    blocks = full[: nblocks * b].reshape(nblocks, b)
    nxt = full[1 : nblocks * b + 1].reshape(nblocks, b)  # word q+1 for every q
    q, s = _block_layout(b)
    mask = np.uint64((1 << b) - 1)
    out = np.empty((nblocks, 32), dtype=np.int64)
    for j in range(32):
        lo = blocks[:, q[j]]
        hi = nxt[:, q[j]]
        out[:, j] = (((hi << np.uint64(32)) | lo) >> np.uint64(s[j])) & mask
    return out.reshape(-1)[:count]


@dataclass
class BitPackedCSR:
    """Pattern of a CSR matrix with bit-packed column indices (ADR-007)."""

    n: int
    b: int
    nnz: int
    rowptr: np.ndarray  # int64 [n+1], offsets in edges
    words: np.ndarray  # uint32 [num_words(nnz, b)], LSB-first stream + 2 zero words

    @property
    def index_bytes(self) -> int:
        """Bytes of the packed index stream (padding included)."""
        return int(self.words.nbytes)


def encode(rowptr: np.ndarray, col: np.ndarray, n: int | None = None,
           b: int | None = None) -> BitPackedCSR:
    """Pack a CSR pattern (e.g. A+I from ``norm.add_self_loops``).

    ``b`` defaults to ⌈log₂ n⌉ for the column range ``n``; a wider ``b`` (≤ 32) may be
    forced, e.g. byte/word-aligned widths for the task-3.5 ablation.
    """
    rowptr = np.ascontiguousarray(rowptr, dtype=np.int64)
    n = int(rowptr.size - 1) if n is None else int(n)
    b_min = bits_for(max(n, 1))
    if b is None:
        b = b_min
    elif not b_min <= b <= 32:
        raise ValueError(f"b must be in [{b_min}, 32] for n = {n}")
    words = pack_bits(col, b)
    return BitPackedCSR(n=n, b=b, nnz=int(col.size), rowptr=rowptr, words=words)


def encode_graph(g, self_loops: bool = True) -> BitPackedCSR:
    """Bit-packed pattern of A+I (default, what the kernels use) or of A."""
    from ..norm import add_self_loops

    if self_loops:
        rp, c = add_self_loops(g.rowptr, g.col, g.n)
    else:
        rp, c = g.rowptr, g.col
    return encode(rp, c, g.n)


def decode(m: BitPackedCSR) -> tuple[np.ndarray, np.ndarray]:
    """(rowptr int64, col int32) — for tests."""
    return m.rowptr, unpack_bits(m.words, m.b, m.nnz).astype(np.int32)
