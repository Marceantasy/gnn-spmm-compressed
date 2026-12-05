# Setup, reproduction and engineering notes

This file collects everything needed to rebuild the environment and re-run every experiment, plus
the performance-engineering pitfalls found along the way. Design decisions and their rationale
live in [`DECISIONS.md`](DECISIONS.md) (ADR-001 … ADR-022, in Spanish).

## Hardware and software used

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 6GB Laptop GPU (GA107, Ampere), 50 W TGP |
| Compute capability | **8.6** → `-gencode=arch=compute_86,code=sm_86` |
| SMs | 20 (2560 CUDA cores) |
| VRAM | 6 GB GDDR6 (~5.3 GB usable under WDDM) |
| L2 cache | **1.5 MB** |
| Memory | 96-bit bus, 5486 MHz → **131.7 GB/s theoretical peak** |
| Sustained SM clock under load | 1.725 GHz (measured with `nvidia-smi`; rated boost 2.1 GHz) |
| Driver / CUDA | 610.91 (Windows), nvcc 13.2.86 from pip wheels |
| PyTorch | 2.15.0+cu132 (torch_geometric 2.8.1, ogb 1.3.6, scipy 1.18.1, numpy 2.5.5) |
| Host | WSL2 Ubuntu 24.04, i5-13420H, 11 GB RAM + 16 GB swap for WSL, gcc 13.3, Python 3.12.3 |

`python scripts/env_report.py` prints this report; `gnnspmm.envinfo.env_metadata()` is attached
to every results CSV (GPU, CC, SMs, L2, peak bandwidth, versions, git commit).

## Repository layout

```
csrc/
  spmm_kernel.cuh        shared SpMM kernel, templated on an index source (CsrIndex, BitIndex)
  spmm_csr.cu            CSR32 wrappers (pattern-only and explicit values)
  spmm_bitpacked.cu      bit-packed SpMM + decode-only kernel (bitunpack)
  spmm_cusparse.cu       cusparseSpMM baseline (CSR int32, row-major dense, algs 0-3)
  trivial_kernel.cu      toolchain smoke test
src/gnnspmm/
  ext.py                 JIT build of the extensions (flags and -arch in one place)
  data.py                dataset loading + canonicalization (A ∪ Aᵀ, dedup, sorted cols), .npz cache
  norm.py                A+I and dinv = deg^-1/2 (Â = D^-1/2 (A+I) D^-1/2)
  formats/bitpacked.py   CPU bit-packing (vectorized per 32-index block)
  spmm.py                device-resident formats and aggregation functions f(A, X) -> Â X
  reference.py           torch.sparse reference and dense Â for tests
  autograd.py            SymmetricAggregate: backward reuses the forward kernel (Âᵀ = Â)
  models.py              2-layer GCN with selectable backend + PyG reference model
  reorder.py             vertex orders (degree, BFS, RCM, CM) and locality metrics
bench/
  harness.py             CUDA-event timing, warmup, median/p10/p90, L2 flush, noise warnings, CSV
  metrics.py             byte models (min / gather), effective GB/s, % of peak
  bench_spmm.py          all methods × feature widths
  bench_ablation_csr.py  lanes-per-row × ILP grid of the CSR32 kernel
  bench_decode.py        decode-only cost (best of 5 rounds)
  bench_reorder.py       orders × formats + locality, with a timing consistency check
  bench_torch_backward.py native torch.sparse backward vs symmetric backward
scripts/                 env.sh, setup_cuda_home.sh, inspect_dataset.py, train_gcn.py, plot_results.py
tests/                   pytest suite (>1 500 tests), graph generators in tests/graphs.py
results/                 CSVs (versioned) and plots/ (generated only from the CSVs)
```

Heavy artifacts live outside the repo: the virtualenv, the datasets (`$GNNSPMM_DATA`, default
`~/data/gnnspmm`) and the JIT cache (`~/.cache/torch_extensions/`).

## Installation (no sudo required)

```bash
uv venv ~/.venvs/gnn-spmm --python 3.12
uv pip install -p ~/.venvs/gnn-spmm torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
uv pip install -p ~/.venvs/gnn-spmm -r requirements.txt
# nvcc from pip — pin the three pieces to the same minor version (see pitfalls)
uv pip install -p ~/.venvs/gnn-spmm 'nvidia-cuda-nvcc==13.2.*' 'nvidia-nvvm==13.2.*' 'nvidia-cuda-crt==13.2.*'
bash scripts/setup_cuda_home.sh          # builds a CUDA_HOME shim in ~/.local/cuda-13.2-pip
uv pip install -p ~/.venvs/gnn-spmm -e . --no-deps

source scripts/env.sh                    # every shell: venv + CUDA_HOME + arch + data dir
python -c "from gnnspmm import ext; ext.trivial(verbose=True)"   # first JIT build ~2 min
python -m pytest -q -m "not slow"        # ~40 s; drop -m to include full-dataset tests
```

For another GPU, set `GNNSPMM_ARCH` (e.g. `89`) before sourcing `env.sh`.

## Reproducing the results

```bash
python scripts/inspect_dataset.py reddit                     # download, canonicalize, cache
python bench/bench_spmm.py --dataset reddit --feat 8 16 32 64 128 256
python bench/bench_ablation_csr.py --dataset arxiv
python bench/bench_decode.py --dataset reddit
python bench/bench_reorder.py --dataset reddit               # ~25 min first time (orders are cached)
python bench/bench_torch_backward.py --dataset reddit
python scripts/train_gcn.py --dataset arxiv --seeds 0 1 2
python scripts/train_gcn.py --dataset reddit --backends csr32 bitpacked torch_sparse_sym --seeds 0 --epochs 200
python scripts/plot_results.py --all                         # every PNG in results/plots/
```

Commit before running a benchmark: each CSV records the git commit captured when the run starts.

## Benchmark methodology

- Timing with `torch.cuda.Event`, one event pair per repetition; median of 50 repetitions, p10/p90
  reported; warmup of ≥ 10 iterations **and** ≥ 300 ms (the laptop GPU drops to idle clocks after
  any pause, and a count-based warmup left +25 % medians).
- Every method is checked against `torch.sparse` (or float64) before it is timed.
- Every benchmark prints a warning when the p10–p90 spread exceeds 10 %; noisy CSVs are re-run.
- Sub-millisecond kernels (decode-only) are timed as the best of 5 rounds, because intermittent
  interference from other GPU clients under Windows/WDDM inflated whole batches by up to 2.5×.
- `bench_reorder.py` uses a control pair: CSR32 and bit-packed run the same kernel with
  bit-identical output, so if their times differ by > 10 % both are re-measured.

### Traffic model (`bench/metrics.py`)

| component | csr32_binary | csr32_values | bitpacked (b bits) | cusparse / torch.sparse |
|---|---|---|---|---|
| rowptr | 8·(n+1) | 8·(n+1) | 8·(n+1) | 4·(n+1) |
| indices | 4·nnz | 4·nnz | 4·(⌈nnz·b/32⌉ + 2) | 4·nnz |
| values | 0 | 4·nnz | 0 | 4·nnz |
| dinv (row scale) | 4·n | 0 | 4·n | 0 |

Traffic = format bytes + X + Y (n·F·4), where X is counted either once (**min** model, perfect
reuse) or once per edge (**gather** model, nnz·F·4 — the realistic regime when X ≫ L2). Effective
GB/s = traffic / median time; % of peak against 131.7 GB/s. The gather model is not a strict upper
bound: measured values above the peak indicate L2 reuse of X rows.

## Conventions

- Types and layout: `rowptr` int64, `col` int32 sorted within each row, features float32 `[n, F]`
  row-major. Custom kernels store only the pattern of A+I; the normalization is applied as row
  scaling with `dinv`.
- Bit-packed format: `b = max(1, ⌈log₂ n⌉)`, one LSB-first stream of `uint32` words, index k at
  bits `[k·b, k·b + b)`, plus 2 zero padding words so a decoder can always read two words.
- C++ wrappers validate device, dtype, contiguity and shapes, launch on the current PyTorch stream
  and check the launch.
- Results are only reported from CSVs in `results/`; plots are only generated from those CSVs.

## Pitfalls found (and how they were handled)

- **pip nvcc version skew.** `nvidia-cuda-nvcc==13.2.*` pulled `nvvm`/`crt` 13.5 and ptxas failed
  with `Unsupported .version 9.5`. Pin all three packages to `13.2.*`.
- **`torch.utils.cpp_extension` cannot find `lib64/` or `libcudart.so`** in the pip layout;
  `scripts/setup_cuda_home.sh` builds a shim with the expected structure.
- **nvcc `min`/`max` with mixed `int`/`int64_t`** do not resolve in device code; use a ternary.
- **Idle clock drop on the laptop GPU** (P8, 210 MHz): see the ≥ 300 ms warmup above.
- **`ogb 1.3.6` with torch ≥ 2.6** fails to reload its own processed file (`weights_only=True`);
  the loaders read OGB's raw CSVs instead of disabling the safety check.
- **`data.dgl.ai` (PyG's Reddit URL) refused TLS**; the loader falls back to DGL's origin bucket
  `https://dgl-data.s3.amazonaws.com/dataset/reddit.zip` (same file).
- **Reddit preprocessing RAM**: canonicalization peaks at 4.3 GiB; edges are processed and freed
  before the 561 MB feature matrix is loaded.
- **`torch.sparse.mm`'s native backward does not fit in 6 GB on Reddit**: it transposes Â every
  step (+6.5 GB, 31–59× slower than the forward). WDDM does not raise OOM — it spills to host
  memory and training silently stalls (symptoms: VRAM ≈ 5.9/6.1 GB, 100 % utilization, low power).
  The symmetric backward avoids the transpose.
- **Reference cycles keep VRAM alive**: a lambda capturing `self` inside an object that owns GPU
  tensors delays freeing until the cyclic GC runs; use `functools.partial` over the tensor.
  `train_gcn.py` logs the memory held before each run, which must stay constant.
- **Long CPU work right before timing** (e.g. computing a permutation) once inflated a whole batch
  without increasing its spread — hence the control-pair consistency check.
- **Nsight Compute on WSL2** requires enabling GPU performance counters for all users in the
  Windows NVIDIA control panel (otherwise `ERR_NVGPUCTRPERM`). It was not used in this project.
