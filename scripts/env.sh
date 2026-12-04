# Source me at the start of every session:  source scripts/env.sh
source "$HOME/.venvs/gnn-spmm/bin/activate"
export CUDA_HOME="$HOME/.local/cuda-13.2-pip"
export PATH="$CUDA_HOME/bin:$PATH"
export TORCH_CUDA_ARCH_LIST="8.6"
export GNNSPMM_ARCH="86"
export GNNSPMM_DATA="${GNNSPMM_DATA:-$HOME/data/gnnspmm}"   # datasets outside OneDrive
export MAX_JOBS="${MAX_JOBS:-8}"
mkdir -p "$GNNSPMM_DATA"
