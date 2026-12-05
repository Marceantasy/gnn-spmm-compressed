"""Tasks 4.1 / 4.2: autograd of the custom kernels and the GCN backends."""
import numpy as np
import pytest
import torch

from gnnspmm.autograd import symmetric_aggregate
from gnnspmm.models import BACKENDS, GCN, Aggregator
from gnnspmm.reference import adj_hat_dense

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_gradcheck_function_wiring_float64():
    """gradcheck (float64) of SymmetricAggregate with a symmetric dense op."""
    import graphs

    g = graphs.power_law(n=40, avg_deg=4)
    A = torch.from_numpy(adj_hat_dense(g))  # float64, symmetric
    X = torch.randn(g.n, 3, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x: symmetric_aggregate(x, lambda y: A @ y), (X,))


def test_backward_makes_grad_contiguous():
    A = torch.eye(4, dtype=torch.float64)
    seen = []

    def op(y):
        seen.append(y.is_contiguous())
        return A @ y

    X = torch.randn(3, 4, dtype=torch.float64, requires_grad=True)
    Y = symmetric_aggregate(X.t(), op)  # (4, 3), forward input made contiguous
    (Y.t() * torch.randn(3, 4, dtype=torch.float64)).sum().backward()  # grad arrives transposed
    assert all(seen) and len(seen) == 2


@cuda
@pytest.mark.parametrize("backend", ["csr32", "bitpacked"])
@pytest.mark.parametrize("F", [1, 16, 33, 128])
def test_kernel_grad_matches_torch_sparse(small_graph, backend, F):
    """dL/dX of our kernels (custom backward) vs torch.sparse native autograd, float32."""
    g = small_graph
    ref, ours = Aggregator(g, "torch_sparse"), Aggregator(g, backend)
    W = torch.randn(g.n, F, device="cuda")
    X1 = torch.randn(g.n, F, device="cuda", requires_grad=True)
    X2 = X1.detach().clone().requires_grad_(True)
    (ref(X1) * W).sum().backward()
    (ours(X2) * W).sum().backward()
    torch.testing.assert_close(X2.grad, X1.grad, rtol=1e-5, atol=1e-6)


@cuda
@pytest.mark.parametrize("backend", BACKENDS)
def test_gcn_backends_same_logits_and_grads(backend):
    import graphs

    g = graphs.power_law(n=800, avg_deg=10, F=24)
    torch.manual_seed(0)
    ref_model = GCN(24, 32, 5, dropout=0.0).cuda()
    model = GCN(24, 32, 5, dropout=0.0).cuda()
    model.load_state_dict(ref_model.state_dict())
    X = torch.from_numpy(g.x).cuda()
    ref_out = ref_model(X, Aggregator(g, "torch_sparse"))
    out = model(X, Aggregator(g, backend))
    torch.testing.assert_close(out, ref_out, rtol=1e-4, atol=1e-4)  # roadmap 4.2: tol 1e-4
    y = torch.from_numpy(g.y).cuda()
    torch.nn.functional.cross_entropy(ref_out, y).backward()
    torch.nn.functional.cross_entropy(out, y).backward()
    for (n1, p1), (n2, p2) in zip(ref_model.named_parameters(), model.named_parameters()):
        torch.testing.assert_close(p2.grad, p1.grad, rtol=1e-4, atol=1e-5, msg=lambda m: f"{n1}: {m}")


def test_bad_backend():
    import graphs

    with pytest.raises(ValueError):
        Aggregator(graphs.path(), "nope", device="cpu")


@cuda
@pytest.mark.slow
@pytest.mark.parametrize("backend", ["csr32", "bitpacked"])
def test_kernel_grad_arxiv(backend):
    from gnnspmm.data import load_dataset

    g = load_dataset("arxiv")
    ref, ours = Aggregator(g, "torch_sparse"), Aggregator(g, backend)
    W = torch.randn(g.n, 64, device="cuda")
    X1 = torch.randn(g.n, 64, device="cuda", requires_grad=True)
    X2 = X1.detach().clone().requires_grad_(True)
    (ref(X1) * W).sum().backward()
    (ours(X2) * W).sum().backward()
    torch.testing.assert_close(X2.grad, X1.grad, rtol=1e-4, atol=1e-5)



@cuda
@pytest.mark.parametrize("backend", BACKENDS)
def test_aggregator_frees_gpu_memory_without_gc(backend):
    """Dropping an Aggregator must release its GPU arrays immediately (no reference cycle)."""
    import gc

    import graphs

    g = graphs.power_law(n=20_000, avg_deg=20)
    gc.collect()
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    gc.disable()
    try:
        agg = Aggregator(g, backend)
        X = torch.randn(g.n, 8, device="cuda")
        agg(X)
        del X
        assert torch.cuda.memory_allocated() > before
        del agg
        torch.cuda.synchronize()
        assert torch.cuda.memory_allocated() == before
    finally:
        gc.enable()



@cuda
def test_torch_sparse_sym_matches_native(small_graph):
    """The symmetric-backward reference gives the same gradient as torch's native autograd."""
    g = small_graph
    W = torch.randn(g.n, 9, device="cuda")
    grads = []
    for backend in ("torch_sparse", "torch_sparse_sym"):
        X = torch.ones(g.n, 9, device="cuda", requires_grad=True)
        (Aggregator(g, backend)(X) * W).sum().backward()
        grads.append(X.grad)
    torch.testing.assert_close(grads[1], grads[0], rtol=1e-5, atol=1e-6)


def test_write_csv_incremental(tmp_path):
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
    import harness
    import pandas as pd

    rows = [{"a": 1}]
    p = harness.write_csv(rows, "train", "toy", tmp_path, meta={"git_commit": "x"})
    rows.append({"a": 2})
    p2 = harness.write_csv(rows, "train", "toy", tmp_path, meta={"git_commit": "x"}, path=p)
    assert p2 == p and pd.read_csv(p).a.tolist() == [1, 2]
    assert len(list(tmp_path.glob("*.csv"))) == 1
