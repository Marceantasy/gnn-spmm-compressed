"""Environment / hardware metadata. Used by scripts/env_report.py and attached to every benchmark CSV."""
from __future__ import annotations

import ctypes
import platform
import subprocess
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def git_commit() -> str:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = subprocess.call(["git", "diff", "--quiet", "HEAD"], cwd=REPO_ROOT, stderr=subprocess.DEVNULL) != 0
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _cudart_attr(attr: int, device: int = 0) -> int | None:
    """cudaDeviceGetAttribute via the libcudart bundled with PyTorch."""
    import torch  # noqa: F401  (ensures the CUDA runtime libs are loadable)

    for name in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
        try:
            lib = ctypes.CDLL(name)
            break
        except OSError:
            continue
    else:
        return None
    val = ctypes.c_int()
    if lib.cudaDeviceGetAttribute(ctypes.byref(val), attr, device) != 0:
        return None
    return val.value


# cudaDeviceAttr enum values (driver_types.h)
_ATTR_MEM_CLOCK_KHZ = 36  # cudaDevAttrMemoryClockRate
_ATTR_BUS_WIDTH_BITS = 37  # cudaDevAttrGlobalMemoryBusWidth
_ATTR_L2_BYTES = 38  # cudaDevAttrL2CacheSize


def gpu_info(device: int = 0) -> dict:
    import torch

    if not torch.cuda.is_available():
        return {"gpu": "none"}
    p = torch.cuda.get_device_properties(device)
    mem_khz = _cudart_attr(_ATTR_MEM_CLOCK_KHZ, device)
    bus = _cudart_attr(_ATTR_BUS_WIDTH_BITS, device)
    l2 = _cudart_attr(_ATTR_L2_BYTES, device) or getattr(p, "L2_cache_size", None)
    # DDR: 2 transfers per reported clock.
    peak_bw = 2 * mem_khz * 1e3 * bus / 8 / 1e9 if mem_khz and bus else None
    return {
        "gpu": p.name,
        "compute_capability": f"{p.major}.{p.minor}",
        "sm_count": p.multi_processor_count,
        "vram_gib": round(p.total_memory / 2**30, 2),
        "l2_bytes": l2,
        "mem_clock_mhz": mem_khz / 1e3 if mem_khz else None,
        "bus_width_bits": bus,
        "peak_bw_gbs": round(peak_bw, 1) if peak_bw else None,
    }


def env_metadata() -> dict:
    import torch

    d = gpu_info()
    d.update(
        torch=torch.__version__,
        torch_cuda=torch.version.cuda,
        python=platform.python_version(),
        git_commit=git_commit(),
    )
    return d
