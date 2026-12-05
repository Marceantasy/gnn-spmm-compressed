"""Print a hardware/software report (used to fill the hardware table of docs/SETUP.md)."""
import importlib
import shutil
import subprocess

from gnnspmm.envinfo import env_metadata


def _cmd(args):
    if shutil.which(args[0]) is None:
        return "NOT FOUND"
    out = subprocess.run(args, capture_output=True, text=True)
    return (out.stdout or out.stderr).strip()


def main():
    for k, v in env_metadata().items():
        print(f"{k:20s} {v}")
    print(f"{'driver':20s} {_cmd(['nvidia-smi', '--query-gpu=driver_version', '--format=csv,noheader'])}")
    print(f"{'nvcc':20s} {_cmd(['nvcc', '--version']).splitlines()[-1]}")
    print(f"{'ncu':20s} {_cmd(['ncu', '--version']).splitlines()[-1]}")
    for m in ["torch_geometric", "ogb", "scipy", "numpy", "pytest"]:
        try:
            print(f"{m:20s} {importlib.import_module(m).__version__}")
        except Exception as e:  # noqa: BLE001
            print(f"{m:20s} MISSING ({type(e).__name__})")


if __name__ == "__main__":
    main()
