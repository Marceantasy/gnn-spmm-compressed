# Compressed-adjacency SpMM for GNNs in CUDA

Custom CUDA kernels for the core operation of graph neural networks — sparse × dense matrix
multiplication **Y = Â·X** — over CSR graphs with **bit-packed column indices**, benchmarked
against **cuSPARSE** and `torch.sparse`, wired into PyTorch with a custom **autograd** backward, and
used to train a GCN full-batch on **Reddit (115 M edges) inside a 6 GB laptop GPU**.

The project is a performance-engineering study: every claim below is backed by a CSV in
[`results/`](results/), every figure is regenerated from those CSVs, and every design choice has a
written decision record ([`docs/DECISIONS.md`](docs/DECISIONS.md), in Spanish).

**Hardware:** NVIDIA RTX 3050 6 GB Laptop (GA107, sm_86, 20 SMs, 1.5 MB L2, 131.7 GB/s peak DRAM
bandwidth, 50 W) · CUDA 13.2 · PyTorch 2.15 · WSL2.

## Highlights

- **Matched or beat cuSPARSE** with a hand-written kernel: 0.90–1.05× its time on ogbn-arxiv and
  0.94–1.00× on Reddit for F ≥ 32. The decisive optimization was **memory-level parallelism**
  (8 independent loads in flight per lane), which took the kernel from 2.0× slower to 1.05×.
- **Bit-packed indices** (⌈log₂ n⌉ = 18 bits) cut index storage by 44 % with **zero measurable
  decode cost** (32-bit packing ties plain CSR; the decode-only kernel streams at ~95 % of peak
  DRAM bandwidth) — but only −0.3 to −2 % of SpMM time, because the kernel is bound by gathering
  rows of X.
- **Vertex reordering (BFS/RCM/Cuthill–McKee) gives 25–51 % speed-ups**, an order of magnitude more
  than compression, and makes compression pay off more (Reddit, F = 32: −2.0 % → −3.5 %).
- **Training:** identical accuracy to PyTorch / PyG references (arxiv 69.10 % vs 69.16 % / 69.01 %,
  Reddit 95.05 % for all backends), **1.32× faster epochs** on arxiv, and Reddit full-batch training
  in **2.25 GB of VRAM** (vs 2.91 GB for the cuSPARSE-based reference). PyTorch's native sparse
  backward needs +6.5 GB on Reddit and does not fit; the symmetric backward used here reuses the
  forward kernel (Âᵀ = Â).
- **Roofline:** every method sits at ~0.45 FLOP/byte on the memory roof — the workload is purely
  bandwidth-bound, which explains all of the above.

## Kernel design

All formats share one kernel (`csrc/spmm_kernel.cuh`), templated on an *index source* policy —
`CsrIndex` (load `col[e]`) or `BitIndex` (decode from the packed stream) — so formats differ
**only** in how a column index is obtained and comparisons isolate the format itself.

- **Row-per-warp with a warp-uniform loop.** Each warp owns a row (or `32/G` rows for a group size
  `G`); the neighbor loop runs to the longest row in the warp (`__reduce_max_sync`) and shorter
  rows are predicated off instead of branching, so groups never diverge and one load instruction
  serves all rows of the warp.
- **Coalesced index loads + warp broadcast.** Lanes load 32 consecutive column indices at once and
  broadcast them with `__shfl_sync`.
- **Vectorized feature access.** Each lane owns 4 consecutive features and reads them as one
  `float4` (16-byte aligned path), with a scalar fallback for any `F` or alignment.
- **Instruction-level / memory-level parallelism.** `U = 8` neighbors per step issue all their row
  loads before any accumulation; ablation (`results/ablation_csr_*.csv`) shows this is the whole
  win (U = 1 → 8: 2.02× → 1.05× of cuSPARSE at F = 32 on arxiv), while splitting warps across
  rows never helped on this GPU.
- **Bit unpacking.** Index `k` lives at bits `[k·b, k·b+b)` of an LSB-first `uint32` stream padded
  with two zero words, so each lane decodes with two 32-bit loads, a 64-bit funnel (`hi<<32 | lo`),
  a shift and a 64-bit mask (valid for b = 32), with no bounds checks.
- **Normalization without per-edge values.** Â = D^-1/2 (A+I) D^-1/2 is applied as a pre-scale of
  X and a post-scale of Y, so the kernels read only the graph pattern (4.02 B/edge for CSR32,
  2.27 B/edge bit-packed, vs 8.01 B/edge for cuSPARSE's indices + values on Reddit).
- **Integration.** PyTorch C++/CUDA extensions (JIT), input validation in the C++ wrappers, launches
  on the current stream, a `cusparseSpMM` wrapper (4 algorithms) as baseline, and an
  `autograd.Function` whose backward calls the same kernel.

## Performance methodology

- CUDA-event timing per repetition, median of 50 with p10/p90, warmup of ≥ 10 iterations **and**
  ≥ 300 ms (the laptop GPU drops to 210 MHz when idle; a count-based warmup inflated medians by
  25 %), optional L2 flush, results correctness-checked before timing.
- Traffic models (min = X read once, gather = one X row per edge), effective GB/s and % of peak,
  roofline with a computed FP32 peak (20 SMs × 128 lanes × 2 × 1.725 GHz sustained clock).
- Noise control: automatic warnings when the p10–p90 spread exceeds 10 %, best-of-5 rounds for
  sub-millisecond kernels (WDDM interference), a control-pair consistency check (two methods that
  must tie), and `nvidia-smi` clock/thermal logging during long runs (no throttling observed).
- Ablations isolate each effect: lanes-per-row × ILP grid, forced bit widths (18/24/32 bits) to
  measure decode cost, reversed RCM to separate locality from scheduling order.

## Results

### Custom kernel vs cuSPARSE

Time relative to the best cuSPARSE algorithm (< 1 = faster). Sources:
`results/spmm_arxiv_20261204-1942.csv`, `results/spmm_reddit_20261204-1956.csv`.

| F | 32 | 64 | 128 | 256 |
|---|---|---|---|---|
| arxiv — custom CSR32 | 1.05 | **0.96** | **0.90** | **0.94** |
| arxiv — `torch.sparse.mm` | 1.07 | 1.06 | 1.06 | 1.06 |
| Reddit — custom CSR32 | **0.94** | **0.98** | **0.99** | 1.00 |
| Reddit — `torch.sparse.mm` | 1.00 | 1.01 | 1.00 | 1.00 |

![relative time on Reddit](results/plots/spmm_reddit_20261204-1956_slowdown.png)

### Index compression

Bit-packed time / CSR32 time, same kernel. Sources: `results/spmm_arxiv_20261204-2031.csv`,
`results/spmm_reddit_20261204-2054.csv`, `results/decode_reddit_20261204-2056.csv`.

| F | 8 | 16 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| arxiv, 18 bits | 0.994 | 0.994 | 0.987 | 0.991 | 0.997 | 0.997 |
| Reddit, 18 bits | **0.982** | **0.983** | **0.980** | 0.990 | 0.995 | 0.995 |
| Reddit, 24 bits (byte-aligned) | 0.993 | 0.990 | 0.988 | 0.994 | 0.997 | 0.996 |
| Reddit, 32 bits (same bytes as CSR32) | 1.002 | 1.000 | 0.998 | 0.998 | 0.999 | 0.998 |

Decoding is free (32-bit packing ties CSR32), and the gain is small because each edge re-reads a
row of X from DRAM: at F = 32 the indices are only ~3 % of the traffic.

![compression on Reddit](results/plots/spmm_reddit_20261204-2054_compression.png)

### Locality vs compression

Time relative to CSR32 in the original vertex order. Locality = mean |i − j| between neighbors as a
percentage of n (random ≈ 33 %). Sources: `results/reorder_arxiv_20261204-2306.csv`,
`results/reorder_reddit_20261204-2322.csv`.

| order | locality (arxiv / Reddit) | arxiv F = 16 / 32 / 64 / 128 | Reddit F = 16 / 32 / 64 / 128 |
|---|---|---|---|
| original | 33.2 / 33.3 % | 1.00 / 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 / 1.00 |
| degree | 18.5 / 15.9 % | 0.83 / 0.88 / 0.91 / 0.94 | 0.72 / 0.83 / 0.87 / 0.91 |
| BFS | 10.4 / 14.4 % | 0.75 / 0.72 / 0.74 / 0.77 | 0.53 / 0.58 / 0.65 / 0.75 |
| RCM | 13.3 / 16.6 % | 1.08 / 0.99 / 0.85 / 0.81 | **0.49 / 0.57 / 0.64 / 0.73** |
| Cuthill–McKee (RCM reversed) | 13.3 / 16.6 % | **0.73 / 0.70 / 0.72 / 0.75** | 0.50 / 0.60 / 0.67 / 0.76 |

RCM and Cuthill–McKee have *identical* locality, yet on arxiv the kernel takes 2.24 ms vs 1.51 ms
at F = 16: RCM places the heaviest rows at the end of the index space, so their blocks are
dispatched last and the kernel waits on a tail. cuSPARSE's load-balanced algorithm is unaffected.
On Reddit hubs are far less extreme (max degree ≈ 44× mean vs ≈ 960× on arxiv) and the effect
disappears.

![reordering on Reddit](results/plots/reorder_reddit_20261204-2322_reorder.png)

### GCN training

2-layer GCN, hidden 256. Sources: `results/train_arxiv_20261204-2117.csv` (3 seeds × 500 epochs),
`results/train_reddit_20261204-2235.csv` (200 epochs), `results/backward_reddit_20261204-2334.csv`.

| | test accuracy | ms / epoch | peak VRAM |
|---|---|---|---|
| arxiv — `torch.sparse` | 69.16 % | 124.0 | 0.87 GB |
| arxiv — PyG `GCNConv` | 69.01 % | 129.2 | 0.90 GB |
| arxiv — **custom CSR32** | **69.10 %** | **93.8** | 0.88 GB |
| arxiv — **bit-packed** | **69.10 %** | **93.7** | 0.89 GB |
| Reddit — cuSPARSE via `torch.sparse` (symmetric backward) | 95.05 % | 2357 | 2.91 GB |
| Reddit — **custom CSR32** | 95.05 % | 2355 | 2.45 GB |
| Reddit — **bit-packed** | 95.05 % | 2343 | **2.25 GB** |

PyTorch's native backward of `torch.sparse.mm` transposes Â at every step: on Reddit it takes
5.1–5.6 s (vs 87–180 ms for the forward) and +6.5 GB, which does not fit in 6 GB.

### Roofline

![roofline](results/plots/roofline.png)

All methods sit at ~0.45 FLOP/byte (gather model) on the 131.7 GB/s roof, two orders of magnitude
below the ~8.8 TFLOP/s compute peak. With perfect reuse of X the intensity would rise to ~4
FLOP/byte on arxiv and ~63 on Reddit — near the ridge point (≈ 67) — which is the headroom that
locality-improving reorderings start to reclaim.

## Takeaways

1. GNN aggregation on a small-L2 GPU is DRAM-bandwidth-bound, and the dominant traffic is
   re-reading feature rows, not reading the graph.
2. Compressing indices to ⌈log₂ n⌉ bits saves memory (and VRAM for training) at no decode cost,
   but moves runtime only slightly.
3. Locality is the main lever: a cheap reordering yields 25–50 %, and compression gains grow with
   it.
4. A simple row-per-warp kernel can match cuSPARSE if it keeps enough loads in flight, but it is
   sensitive to where heavy rows appear; a degree-sorted dispatch order is the natural next step.

## Limitations

- One GPU (a 50 W laptop part under WSL2/WDDM), two datasets, float32 only.
- No hardware-counter profiling (Nsight Compute): statements about L2 reuse are inferences backed by
  traffic models and controlled experiments, not counter measurements.
- cuSPARSE remains ahead on arxiv at small F (1.08–1.10× at F = 8–16) and on reordered Reddit at
  F ≥ 64 (4–8 %).
- Absolute arxiv accuracy (~69 %) is that of a 2-layer GCN without batch norm; backend comparisons
  are relative.
- Block gap encoding (adaptive compression) was designed but not implemented.

## Reproducing

```bash
source scripts/env.sh                         # after the one-time setup in docs/SETUP.md
python -m pytest -q -m "not slow"             # >1 500 tests vs torch.sparse / float64
python bench/bench_spmm.py --dataset reddit --feat 8 16 32 64 128 256
python bench/bench_reorder.py --dataset reddit
python scripts/train_gcn.py --dataset arxiv --seeds 0 1 2
python scripts/plot_results.py --all          # every figure, from the CSVs
```

Full setup (no-sudo CUDA toolchain from pip wheels), the list of experiments, the traffic model and
the pitfalls found along the way are in [`docs/SETUP.md`](docs/SETUP.md).

## Repository layout

```
csrc/        CUDA kernels (shared SpMM kernel, CSR32, bit-packed, cuSPARSE wrapper)
src/gnnspmm/ data loading, formats, device structures, autograd, GCN, reorderings
bench/       timing harness, traffic model and all experiments
scripts/     environment, dataset inspection, training, plotting
tests/       correctness tests and graph generators
results/     CSVs and generated plots
docs/        setup notes and design decision records
```
