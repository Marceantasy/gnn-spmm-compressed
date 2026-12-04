#!/usr/bin/env bash
# Builds a CUDA_HOME "shim" from the NVIDIA pip wheels installed in the venv
# (no sudo / no system CUDA Toolkit needed). See docs/DECISIONS.md ADR-003.
#   usage: bash scripts/setup_cuda_home.sh [VENV] [DEST]
set -euo pipefail
VENV=${1:-$HOME/.venvs/gnn-spmm}
DEST=${2:-$HOME/.local/cuda-13.2-pip}
PYVER=$("$VENV/bin/python" -c 'import sys;print(f"{sys.version_info.major}.{sys.version_info.minor}")')
SRC="$VENV/lib/python$PYVER/site-packages/nvidia/cu13"
[[ -x "$SRC/bin/nvcc" ]] || { echo "nvcc not found in $SRC; run: uv pip install 'nvidia-cuda-nvcc==13.2.*' 'nvidia-nvvm==13.2.*' 'nvidia-cuda-crt==13.2.*'"; exit 1; }
rm -rf "$DEST"; mkdir -p "$DEST/lib64"
for d in bin include nvvm cccl; do [[ -e "$SRC/$d" ]] && ln -s "$SRC/$d" "$DEST/$d"; done
for f in "$SRC"/lib/*; do ln -s "$f" "$DEST/lib64/$(basename "$f")"; done
# unversioned names expected by the linker (-lcudart, -lcusparse)
for so in "$SRC"/lib/lib*.so.*; do
  base=$(basename "$so"); plain=${base%%.so.*}.so
  [[ -e "$DEST/lib64/$plain" ]] || ln -s "$so" "$DEST/lib64/$plain"
done
ln -s lib64 "$DEST/lib"
echo "CUDA_HOME shim ready: $DEST"
"$DEST/bin/nvcc" --version | tail -1
