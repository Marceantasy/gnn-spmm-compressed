"""Dataset loading and canonicalization (ADR-005).

Every graph goes through :func:`canonicalize_edges`, which returns the binary
adjacency A as CSR with:

* A symmetric (A <- A ∪ Aᵀ),
* no duplicate edges and no self-loops (A+I is built later, task 1.4),
* columns sorted ascending within each row,
* ``rowptr`` int64 and ``col`` int32 (ADR-010).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


def data_root() -> Path:
    """Root for datasets (outside the repo and OneDrive, ADR-001)."""
    return Path(os.environ.get("GNNSPMM_DATA", Path.home() / "data" / "gnnspmm"))


@dataclass
class Graph:
    name: str
    n: int
    rowptr: np.ndarray  # int64 [n+1]
    col: np.ndarray  # int32 [nnz], sorted within each row
    x: np.ndarray  # float32 [n, F], C-contiguous
    y: np.ndarray  # int64 [n]
    split: dict[str, np.ndarray]  # "train"/"valid"/"test" -> int64 node ids
    stats: dict = field(default_factory=dict)  # canonicalization stats

    @property
    def nnz(self) -> int:
        return int(self.col.shape[0])

    def degrees(self) -> np.ndarray:
        return np.diff(self.rowptr)

    def to_scipy(self):
        import scipy.sparse as sp

        data = np.ones(self.nnz, dtype=np.float32)
        return sp.csr_matrix((data, self.col, self.rowptr), shape=(self.n, self.n))


def _dedup_sorted(keys: np.ndarray) -> np.ndarray:
    """Drop repeated values of an already sorted 1-D array."""
    if keys.size == 0:
        return keys
    keep = np.empty(keys.size, dtype=bool)
    keep[0] = True
    np.not_equal(keys[1:], keys[:-1], out=keep[1:])
    return keys[keep]


def canonicalize_edges(src, dst, n: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Directed edge list -> canonical symmetric CSR (rowptr int64, col int32).

    Memory-conscious: edges are encoded as int64 keys ``u*n + v`` and sorted
    in place, so the peak is a few int64 copies of the edge list (no scipy COO
    with int64 indices plus data).

    Returns ``(rowptr, col, stats)``, where ``stats`` records what the input
    contained: ``self_loops``, ``duplicates`` (directed, excluding self-loops),
    ``directed_unique`` and ``symmetric_input``.
    """
    src = np.asarray(src)
    dst = np.asarray(dst)
    if src.shape != dst.shape or src.ndim != 1:
        raise ValueError("src and dst must be 1-D arrays of equal length")
    if n >= 2**31:
        raise ValueError("n must fit in int32 (ADR-010)")
    m_in = int(src.size)
    if m_in and (min(src.min(), dst.min()) < 0 or max(src.max(), dst.max()) >= n):
        raise ValueError("edge endpoint out of range [0, n)")

    keys = src.astype(np.int64) * n + dst.astype(np.int64)
    loop = src == dst
    n_loops = int(np.count_nonzero(loop))
    if n_loops:
        keys = keys[~loop]
    del loop
    m_no_loops = int(keys.size)

    keys.sort()
    keys = _dedup_sorted(keys)
    m_dir = int(keys.size)

    # Add reversed edges, then sort + dedup again.
    rev = (keys % n) * n + keys // n
    both = np.concatenate([keys, rev])
    del keys, rev
    both.sort()
    both = _dedup_sorted(both)
    m_sym = int(both.size)

    rows = both // n
    col = (both - rows * n).astype(np.int32)
    del both
    counts = np.bincount(rows, minlength=n)
    del rows
    rowptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=rowptr[1:])

    stats = {
        "edges_in": m_in,
        "self_loops": n_loops,
        "duplicates": m_no_loops - m_dir,
        "directed_unique": m_dir,
        "symmetric_input": m_sym == m_dir,
        "nnz": m_sym,
    }
    return rowptr, col, stats


def _read_csv(path: Path, dtype) -> np.ndarray:
    import pandas as pd

    return pd.read_csv(path, header=None, dtype=dtype).to_numpy()


def _ensure_ogb_download(name: str, root: Path) -> Path:
    """Download an OGB node dataset if needed; return its directory.

    We read OGB's raw CSVs ourselves instead of using ``NodePropPredDataset``
    on every load: ogb 1.3.6 re-opens its processed file with ``torch.load``,
    which fails under torch >= 2.6 (``weights_only=True``). The first
    instantiation (download + process) does not hit that path.
    """
    d = root / name.replace("-", "_")
    if not (d / "raw" / "edge.csv.gz").exists():
        from ogb.nodeproppred import NodePropPredDataset

        NodePropPredDataset(name, root=str(root))
    return d


def load_arxiv(root: str | os.PathLike | None = None) -> Graph:
    """ogbn-arxiv (directed citation graph), symmetrized and canonicalized."""
    root = Path(root) if root is not None else data_root() / "raw"
    d = _ensure_ogb_download("ogbn-arxiv", root)
    n = int(_read_csv(d / "raw" / "num-node-list.csv.gz", np.int64)[0, 0])
    ei = _read_csv(d / "raw" / "edge.csv.gz", np.int64)  # [E, 2] (src, dst)
    rowptr, col, stats = canonicalize_edges(ei[:, 0], ei[:, 1], n)
    del ei
    x = _read_csv(d / "raw" / "node-feat.csv.gz", np.float32)
    y = _read_csv(d / "raw" / "node-label.csv.gz", np.int64).reshape(-1)
    split = {
        k: _read_csv(d / "split" / "time" / f"{k}.csv.gz", np.int64).reshape(-1)
        for k in ("train", "valid", "test")
    }
    return Graph(
        name="arxiv",
        n=n,
        rowptr=rowptr,
        col=col,
        x=np.ascontiguousarray(x, dtype=np.float32),
        y=y,
        split=split,
        stats=stats,
    )


REDDIT_URLS = (
    "https://data.dgl.ai/dataset/reddit.zip",  # = torch_geometric Reddit.url
    # Same file, origin bucket behind data.dgl.ai (used when the CDN refuses TLS).
    "https://dgl-data.s3.amazonaws.com/dataset/reddit.zip",
)


def _ensure_reddit_download(d: Path) -> None:
    if (d / "reddit_graph.npz").exists() and (d / "reddit_data.npz").exists():
        return
    import zipfile

    from torch_geometric.data import download_url

    d.mkdir(parents=True, exist_ok=True)
    last = None
    for url in REDDIT_URLS:
        try:
            p = download_url(url, str(d))
            break
        except Exception as e:  # noqa: BLE001 - try the next mirror
            last = e
    else:
        raise RuntimeError(f"could not download Reddit from {REDDIT_URLS}") from last
    with zipfile.ZipFile(p) as z:
        z.extractall(d)
    os.remove(p)


def load_reddit(root: str | os.PathLike | None = None) -> Graph:
    """Reddit (GraphSAGE / PyG), from PyG's raw files, canonicalized.

    Reads the same raw ``reddit_graph.npz`` / ``reddit_data.npz`` as
    ``torch_geometric.datasets.Reddit`` but skips its int64 ``edge_index`` +
    ``coalesce`` step (several GB of RAM). Edges are canonicalized first and
    freed before the 561 MB feature matrix is loaded, to keep the peak low.
    Split: ``node_types`` 1/2/3 = train/valid/test (as PyG's masks).
    """
    import scipy.sparse as sp

    root = Path(root) if root is not None else data_root() / "raw"
    d = root / "reddit" / "raw"
    _ensure_reddit_download(d)

    adj = sp.load_npz(d / "reddit_graph.npz").tocoo()
    n = int(adj.shape[0])
    assert adj.shape == (n, n)
    nonunit = int(np.count_nonzero(adj.data != 1))
    row, colx = adj.row, adj.col
    del adj
    rowptr, col, stats = canonicalize_edges(row, colx, n)
    del row, colx
    stats["nonunit_weights"] = nonunit

    with np.load(d / "reddit_data.npz", allow_pickle=False) as z:
        x = np.ascontiguousarray(z["feature"], dtype=np.float32)
        y = np.asarray(z["label"], dtype=np.int64).reshape(-1)
        types = np.asarray(z["node_types"]).reshape(-1)
    split = {
        k: np.flatnonzero(types == t).astype(np.int64)
        for k, t in (("train", 1), ("valid", 2), ("test", 3))
    }
    assert x.shape[0] == n and y.shape[0] == n
    return Graph(name="reddit", n=n, rowptr=rowptr, col=col, x=x, y=y, split=split, stats=stats)


# ---------------------------------------------------------------------------
# On-disk cache of processed graphs (task 1.2)
# ---------------------------------------------------------------------------

# Bump when canonicalize_edges or a loader changes what it produces.
CACHE_VERSION = 1

_LOADERS = {"arxiv": load_arxiv, "reddit": load_reddit}


def cache_path(name: str) -> Path:
    return data_root() / "processed" / f"{name}_v{CACHE_VERSION}.npz"


def save_graph(g: Graph, path: Path) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {
        "rowptr": g.rowptr,
        "col": g.col,
        "x": g.x,
        "y": g.y,
        "meta": np.array(json.dumps({"name": g.name, "n": g.n, "stats": g.stats})),
    }
    arrays.update({f"split_{k}": v for k, v in g.split.items()})
    tmp = path.with_name(path.name + ".tmp.npz")
    np.savez(tmp, **arrays)  # uncompressed: loading speed matters more than disk
    os.replace(tmp, path)


def read_graph(path: Path) -> Graph:
    import json

    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta"]))
        split = {k[len("split_"):]: z[k] for k in z.files if k.startswith("split_")}
        return Graph(
            name=meta["name"],
            n=int(meta["n"]),
            rowptr=z["rowptr"],
            col=z["col"],
            x=z["x"],
            y=z["y"],
            split=split,
            stats=meta["stats"],
        )


def load_dataset(name: str, cache: bool = True, rebuild: bool = False) -> Graph:
    """Load a canonical graph by name, using the ``processed/`` cache."""
    if name not in _LOADERS:
        raise KeyError(f"unknown dataset {name!r}; options: {sorted(_LOADERS)}")
    p = cache_path(name)
    if cache and p.exists() and not rebuild:
        return read_graph(p)
    g = _LOADERS[name]()
    if cache:
        save_graph(g, p)
    return g


def graph_digest(g: Graph) -> str:
    """SHA-256 over all arrays (used to check that caching is lossless)."""
    import hashlib

    h = hashlib.sha256()
    arrs = [g.rowptr, g.col, g.x, g.y] + [g.split[k] for k in sorted(g.split)]
    for a in arrs:
        h.update(str((a.dtype.str, a.shape)).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()
