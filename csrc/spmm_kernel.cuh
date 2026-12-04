// Shared SpMM kernel for every CSR-like format (tasks 2.1/2.2/2.8/3.2, ADR-006/007/010/013/017).
// The kernel is templated on an *index source* `Idx` (functor e -> column of edge e):
//   CsrIndex: col[e] (int32)            -> csrc/spmm_csr.cu
//   BitIndex: ADR-007 bit-packed stream -> csrc/spmm_bitpacked.cu
// so two formats differ *only* in how a column index is obtained (task 3.4 compares them).
//
//
//   binary (2.1): Y[i, :] = s[i] * sum_{e in row i} X[idx(e), :]
//   values (2.2): Y[i, :] =        sum_{e in row i} val[e] * X[idx(e), :]
//
// s (row_scale) is optional (s = 1 if absent). With the pattern of A+I,
// X' = dinv ⊙ X and s = dinv the binary kernel computes Â X (variant P of
// ADR-006). The values variant takes Â's float32 values explicitly, like
// cuSPARSE / torch.sparse, for a 1:1 comparison. Both share this kernel
// (template flag VALUES), so they differ only in the per-edge value.
//
// Work split (task 2.8, ADR-017): a *group* of G ∈ {8, 16, 32} consecutive
// lanes owns one row, so a warp handles 32/G rows. Each lane covers 4 feature
// columns per pass, so one pass covers a tile of 4·G columns. Default G = 32
// (fastest everywhere we measured); 8/16 are kept for the ablation. The group loads G
// column indices at once (coalesced) and broadcasts them with
// __shfl_sync(FULL, ., ., G). The neighbor loop runs to the *longest* row in
// the warp (__reduce_max_sync) with shorter rows predicated off, so groups stay
// converged and one load instruction serves all rows of the warp (letting
// groups diverge serialized their loads: measured 1.66× vs cuSPARSE at F=32).
// ILP: U neighbors per step (default 8) — their U row loads are all issued
// before any accumulation, to keep several DRAM requests in flight per lane
// (the main win of task 2.8: U=1 -> U=8 is 1.98× -> 1.03× of cuSPARSE at F=32 on arxiv).
//   VEC4  : lane owns 4 consecutive features (one float4 load per neighbor);
//           requires F % 4 == 0 and 16-byte aligned X/Y.
//   SCALAR: lane owns features lig + G*k, k < 4 (any F, any alignment).
#pragma once
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

namespace spmm_detail {

// ---- index sources -------------------------------------------------------------------------
struct CsrIndex {
  const int32_t* __restrict__ col;
  __device__ __forceinline__ int32_t operator()(int64_t e) const { return __ldg(col + e); }
};

// ADR-007: index e occupies bits [e·b, e·b + b) of an LSB-first uint32 stream with 2 zero
// padding words, so words[q + 1] is always readable. mask = 2^b - 1 computed in 64 bits
// ((1u << 32) is undefined for b = 32).
struct BitIndex {
  const uint32_t* __restrict__ words;
  int b;
  uint64_t mask;
  __device__ __forceinline__ int32_t operator()(int64_t e) const {
    const int64_t bit = e * b;
    const int64_t q = bit >> 5;
    const unsigned s = (unsigned)(bit & 31);
    const uint64_t lo = __ldg(words + q);
    const uint64_t hi = __ldg(words + q + 1);
    return (int32_t)((((hi << 32) | lo) >> s) & mask);
  }
};

// ---- row_scale validation (shared by the binary wrappers) ----------------------------------
inline const float* row_scale_ptr(const c10::optional<torch::Tensor>& row_scale,
                                  const torch::Tensor& X, int64_t n) {
  if (!row_scale.has_value()) return nullptr;
  const auto& s = *row_scale;
  TORCH_CHECK(s.is_cuda() && s.device() == X.device(), "row_scale must be on X's device");
  TORCH_CHECK(s.scalar_type() == torch::kFloat32 && s.dim() == 1 && s.numel() == n &&
                  s.is_contiguous(),
              "row_scale must be a contiguous float32 [n] tensor");
  return s.data_ptr<float>();
}


constexpr int WARP = 32;
constexpr int WARPS_PER_BLOCK = 8;

// Loads this lane's 4 features of X row `xrow` (already offset by the tile).
// `rem` = F - tile: features at offsets >= rem are out of range (loaded as 0).
template <int G, bool VEC4>
__device__ __forceinline__ void load_x(const float* __restrict__ xrow, int lig, int64_t rem,
                                       float v[4]) {
  if constexpr (VEC4) {
    const int f = 4 * lig;
    if (f < rem) {
      const float4 q = __ldg(reinterpret_cast<const float4*>(xrow + f));
      v[0] = q.x; v[1] = q.y; v[2] = q.z; v[3] = q.w;
    } else {
      v[0] = v[1] = v[2] = v[3] = 0.f;
    }
  } else {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const int f = lig + G * k;
      v[k] = f < rem ? __ldg(xrow + f) : 0.f;
    }
  }
}

template <int G, bool VEC4, bool VALUES, int U, class Idx>
__global__ void __launch_bounds__(WARP * WARPS_PER_BLOCK)
spmm_kernel(const int64_t* __restrict__ rowptr, const Idx idx,
                const float* __restrict__ vals, const float* __restrict__ X,
                const float* __restrict__ row_scale, float* __restrict__ Y, int64_t n,
                int64_t F) {
  constexpr unsigned FULL = 0xffffffffu;
  constexpr int R = WARP / G;  // rows per warp
  const int lane = threadIdx.x & (WARP - 1);
  const int lig = lane % G;  // lane in group
  const int64_t warp_id = (blockIdx.x * (int64_t)blockDim.x + threadIdx.x) / WARP;
  if (warp_id * R >= n) return;  // warp-uniform
  const int64_t row = warp_id * R + lane / G;
  const bool valid_row = row < n;

  const int64_t start = valid_row ? rowptr[row] : 0;
  const int len = valid_row ? (int)(rowptr[row + 1] - start) : 0;  // degree < 2^31
  // Warp-uniform trip count: groups stay converged, so one load instruction
  // serves all R rows of the warp; groups whose row is shorter are predicated off.
  const int maxlen = (int)__reduce_max_sync(FULL, (unsigned)len);
  const float s = (valid_row && row_scale) ? row_scale[row] : 1.0f;

  for (int64_t tile = 0; tile < F; tile += 4 * G) {
    const int64_t rem = F - tile;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int off = 0; off < maxlen; off += G) {
      const bool mine = off + lig < len;
      const int32_t my_col = mine ? idx(start + off + lig) : 0;
      float my_val = 0.f;
      if constexpr (VALUES) my_val = mine ? __ldg(vals + start + off + lig) : 0.f;
      const int cnt_g = len - off;                            // this group's valid count (may be <= 0)
      const int cnt_w = (maxlen - off) < G ? (maxlen - off) : G;  // warp-uniform
      int t = 0;
      if constexpr (U > 1) {
        for (; t + U <= cnt_w; t += U) {
          float v[U][4];
          float w[U];
#pragma unroll
          for (int u = 0; u < U; ++u) {
            const int64_t j = __shfl_sync(FULL, my_col, t + u, G);
            w[u] = 1.f;
            if constexpr (VALUES) w[u] = __shfl_sync(FULL, my_val, t + u, G);
            if (t + u < cnt_g) {
              load_x<G, VEC4>(X + j * F + tile, lig, rem, v[u]);
            } else {
              v[u][0] = v[u][1] = v[u][2] = v[u][3] = 0.f;
            }
          }
#pragma unroll
          for (int u = 0; u < U; ++u) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
              if constexpr (VALUES) acc[k] = fmaf(w[u], v[u][k], acc[k]);
              else acc[k] += v[u][k];
            }
          }
        }
      }
      for (; t < cnt_w; ++t) {  // remainder (or everything when U == 1)
        const int64_t j = __shfl_sync(FULL, my_col, t, G);
        float w = 1.f;
        if constexpr (VALUES) w = __shfl_sync(FULL, my_val, t, G);
        if (t < cnt_g) {
          float v[4];
          load_x<G, VEC4>(X + j * F + tile, lig, rem, v);
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            if constexpr (VALUES) acc[k] = fmaf(w, v[k], acc[k]);
            else acc[k] += v[k];
          }
        }
      }
    }
    if (valid_row) {
      float* __restrict__ yrow = Y + row * F;
      if constexpr (VEC4) {
        const int f = 4 * lig;
        if (f < rem) {
          *reinterpret_cast<float4*>(yrow + tile + f) =
              make_float4(s * acc[0], s * acc[1], s * acc[2], s * acc[3]);
        }
      } else {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
          const int f = lig + G * k;
          if (f < rem) yrow[tile + f] = s * acc[k];
        }
      }
    }
  }
}

inline bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

// Lanes per row. Measured (task 2.8, ADR-017): G = 32 is fastest for every F on
// arxiv and Reddit, even F = 32 where 24 of 32 lanes idle in the float4 path;
// G = 8/16 stay available (group=) for the ablation.
inline int auto_group(int64_t /*F*/) { return 32; }

template <int G, bool VALUES, int U, class Idx>
void launch_g(bool vec4, int64_t blocks, int threads, cudaStream_t stream,
              const int64_t* rowptr, Idx idx, const float* vals, const float* X,
              const float* scale, float* Y, int64_t n, int64_t F) {
  auto kernel = vec4 ? spmm_kernel<G, true, VALUES, U, Idx> : spmm_kernel<G, false, VALUES, U, Idx>;
  kernel<<<blocks, threads, 0, stream>>>(rowptr, idx, vals, X, scale, Y, n, F);
}

// Shared launcher: validates group/unroll, picks the float4 path, dispatches G × U.
template <class Idx, bool VALUES>
torch::Tensor launch(const torch::Tensor& rowptr, Idx idx, const float* vals,
                     const torch::Tensor& X, const float* scale_ptr, bool force_scalar,
                     int64_t group, int64_t unroll) {
  TORCH_CHECK(group == 0 || group == 8 || group == 16 || group == 32,
              "group must be 0 (auto), 8, 16 or 32");
  TORCH_CHECK(unroll == 1 || unroll == 4 || unroll == 8, "unroll must be 1, 4 or 8");
  const int64_t n = rowptr.numel() - 1;
  const int64_t F = X.size(1);
  auto Y = torch::empty({n, F}, X.options());
  if (n == 0 || F == 0) return Y;

  const int G = group ? (int)group : auto_group(F);
  const int64_t rows_per_block = (int64_t)WARPS_PER_BLOCK * (WARP / G);
  const int threads = WARP * WARPS_PER_BLOCK;
  const int64_t blocks = (n + rows_per_block - 1) / rows_per_block;
  TORCH_CHECK(blocks <= INT32_MAX, "too many rows");
  auto stream = c10::cuda::getCurrentCUDAStream();
  const bool vec4 = !force_scalar && F % 4 == 0 && aligned16(X.data_ptr()) && aligned16(Y.data_ptr());
  const auto* rp = rowptr.data_ptr<int64_t>();
  const auto* x = X.data_ptr<float>();
  auto* y = Y.data_ptr<float>();
#define GNNSPMM_LAUNCH(GV, UV) \
  launch_g<GV, VALUES, UV, Idx>(vec4, blocks, threads, stream, rp, idx, vals, x, scale_ptr, y, n, F)
  if (unroll == 8) {
    if (G == 8) GNNSPMM_LAUNCH(8, 8);
    else if (G == 16) GNNSPMM_LAUNCH(16, 8);
    else GNNSPMM_LAUNCH(32, 8);
  } else if (unroll == 4) {
    if (G == 8) GNNSPMM_LAUNCH(8, 4);
    else if (G == 16) GNNSPMM_LAUNCH(16, 4);
    else GNNSPMM_LAUNCH(32, 4);
  } else {
    if (G == 8) GNNSPMM_LAUNCH(8, 1);
    else if (G == 16) GNNSPMM_LAUNCH(16, 1);
    else GNNSPMM_LAUNCH(32, 1);
  }
#undef GNNSPMM_LAUNCH
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return Y;
}

}  // namespace spmm_detail
