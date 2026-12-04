"""Phase 0: environment smoke tests (CUDA available, a trivial kernel compiles and runs)."""
import pytest
import torch

from gnnspmm import ext

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")


def test_cuda_available():
    assert torch.cuda.is_available()
    assert torch.version.cuda is not None, "PyTorch build has no CUDA"
    major, minor = torch.cuda.get_device_capability(0)
    assert f"{major}{minor}" == ext.CUDA_ARCH, (
        f"GPU is sm_{major}{minor} but extensions are built for sm_{ext.CUDA_ARCH}"
    )


def test_trivial_kernel_compiles_and_runs():
    mod = ext.trivial()
    assert mod.compiled_arch() == int(ext.CUDA_ARCH) * 10

    g = torch.Generator(device="cuda").manual_seed(0)
    for n in [0, 1, 255, 256, 257, 1_000_003]:
        x = torch.randn(n, device="cuda", generator=g)
        y = torch.randn(n, device="cuda", generator=g)
        expected = 2.5 * x + y
        mod.axpy_(2.5, x, y)
        torch.testing.assert_close(y, expected, rtol=1e-6, atol=1e-6)


def test_trivial_kernel_rejects_bad_input():
    mod = ext.trivial()
    with pytest.raises(RuntimeError):
        mod.axpy_(1.0, torch.zeros(4), torch.zeros(4))  # CPU tensors
