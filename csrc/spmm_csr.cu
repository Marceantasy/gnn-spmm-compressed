// CSR32 SpMM, warp per row (tasks 2.1/2.2, ADR-006/010/013).
//
//   binary (2.1): Y[i, :] = s[i] * sum_{e in row i} X[col[e], :]
//   values (2.2): Y[i, :] =        sum_{e in row i} val[e] * X[col[e], :]
//
// s (row_scale) is optional (s = 1 if absent). With the pattern of A+I,
// X' = dinv ⊙ X and s = dinv the binary kernel computes Â X (variant P of
// ADR-006). The values variant takes Â's float32 values explicitly, like
// cuSPARSE / torch.sparse, for a 1:1 comparison. Both share this kernel
// (template flag VALUES), so they differ only in the per-edge value.
//
// Work split: one warp per row. Each pass over the row covers a tile of 128
// feature columns; lanes load 32 column indices at once (coalesced) and
// broadcast them with __shfl_sync. Two feature paths:
//   VEC4  : lane owns 4 consecutive features, one float4 load per neighbor
//           (requires F % 4 == 0 and 16-byte aligned X/Y).
//   SCALAR: lane owns features lane + 32*k, k < 4 (any F, any alignment).
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAException.h>

namespace {

constexpr unsigned FULL_MASK = 0xffffffffu;
constexpr int WARP = 32;
constexpr int TILE = 128;  // feature columns per pass (both paths)
constexpr int WARPS_PER_BLOCK = 8;

template <bool VEC4, bool VALUES>
__global__ void __launch_bounds__(WARP * WARPS_PER_BLOCK)
spmm_csr_kernel(const int64_t* __restrict__ rowptr, const int32_t* __restrict__ col,
                const float* __restrict__ vals, const float* __restrict__ X,
                const float* __restrict__ row_scale, float* __restrict__ Y, int64_t n,
                int64_t F) {
  const int64_t row = (blockIdx.x * (int64_t)blockDim.x + threadIdx.x) / WARP;
  const int lane = threadIdx.x & (WARP - 1);
  if (row >= n) return;  // warp-uniform: every lane of a warp has the same row

  const int64_t start = rowptr[row];
  const int64_t end = rowptr[row + 1];
  const float s = row_scale ? row_scale[row] : 1.0f;
  float* __restrict__ yrow = Y + row * F;

  for (int64_t tile = 0; tile < F; tile += TILE) {
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int64_t e0 = start; e0 < end; e0 += WARP) {
      const int64_t e = e0 + lane;
      const int32_t my_col = e < end ? __ldg(col + e) : 0;
      float my_val = 0.f;
      if constexpr (VALUES) my_val = e < end ? __ldg(vals + e) : 0.f;
      const int cnt = (end - e0) < WARP ? (int)(end - e0) : WARP;
      for (int t = 0; t < cnt; ++t) {
        const int64_t j = __shfl_sync(FULL_MASK, my_col, t);
        float w = 1.f;
        if constexpr (VALUES) w = __shfl_sync(FULL_MASK, my_val, t);
        const float* __restrict__ xrow = X + j * F + tile;
        if constexpr (VEC4) {
          const int64_t f = 4 * lane;
          if (tile + f < F) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(xrow + f));
            if constexpr (VALUES) {
              acc[0] = fmaf(w, v.x, acc[0]); acc[1] = fmaf(w, v.y, acc[1]);
              acc[2] = fmaf(w, v.z, acc[2]); acc[3] = fmaf(w, v.w, acc[3]);
            } else {
              acc[0] += v.x; acc[1] += v.y; acc[2] += v.z; acc[3] += v.w;
            }
          }
        } else {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int64_t f = lane + WARP * k;
            if (tile + f < F) {
              if constexpr (VALUES) acc[k] = fmaf(w, __ldg(xrow + f), acc[k]);
              else acc[k] += __ldg(xrow + f);
            }
          }
        }
      }
    }
    if constexpr (VEC4) {
      const int64_t f = 4 * lane;
      if (tile + f < F) {
        *reinterpret_cast<float4*>(yrow + tile + f) =
            make_float4(s * acc[0], s * acc[1], s * acc[2], s * acc[3]);
      }
    } else {
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const int64_t f = lane + WARP * k;
        if (tile + f < F) yrow[tile + f] = s * acc[k];
      }
    }
  }
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

void check_csr(const torch::Tensor& rowptr, const torch::Tensor& col, const torch::Tensor& X) {
  TORCH_CHECK(rowptr.is_cuda() && col.is_cuda() && X.is_cuda(), "tensors must be on CUDA");
  TORCH_CHECK(rowptr.device() == X.device() && col.device() == X.device(), "device mismatch");
  TORCH_CHECK(rowptr.scalar_type() == torch::kInt64, "rowptr must be int64");
  TORCH_CHECK(col.scalar_type() == torch::kInt32, "col must be int32");
  TORCH_CHECK(X.scalar_type() == torch::kFloat32, "X must be float32");
  TORCH_CHECK(rowptr.dim() == 1 && rowptr.numel() >= 1, "rowptr must be 1-D with n+1 entries");
  TORCH_CHECK(col.dim() == 1 && X.dim() == 2, "col must be 1-D and X 2-D");
  TORCH_CHECK(rowptr.is_contiguous() && col.is_contiguous() && X.is_contiguous(),
              "rowptr, col and X must be contiguous");
  // Column indices are trusted to lie in [0, X.size(0)) (canonical CSR, checked on the host).
}

template <bool VALUES>
torch::Tensor launch(const torch::Tensor& rowptr, const torch::Tensor& col, const float* vals,
                     const torch::Tensor& X, const float* scale_ptr, bool force_scalar) {
  const int64_t n = rowptr.numel() - 1;
  const int64_t F = X.size(1);
  auto Y = torch::empty({n, F}, X.options());
  if (n == 0 || F == 0) return Y;

  const int threads = WARP * WARPS_PER_BLOCK;
  const int64_t blocks = (n + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;
  TORCH_CHECK(blocks <= INT32_MAX, "too many rows");
  auto stream = c10::cuda::getCurrentCUDAStream();
  const bool vec4 = !force_scalar && F % 4 == 0 && aligned16(X.data_ptr()) && aligned16(Y.data_ptr());
  auto kernel = vec4 ? spmm_csr_kernel<true, VALUES> : spmm_csr_kernel<false, VALUES>;
  kernel<<<blocks, threads, 0, stream>>>(rowptr.data_ptr<int64_t>(), col.data_ptr<int32_t>(), vals,
                                         X.data_ptr<float>(), scale_ptr, Y.data_ptr<float>(), n, F);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return Y;
}

}  // namespace

// rowptr int64 [n+1], col int32 [nnz], X float32 [n_cols, F] contiguous,
// row_scale: optional float32 [n]. Returns Y float32 [n, F].
// force_scalar: use the scalar feature path even if float4 is possible (tests).
torch::Tensor spmm_csr_binary(torch::Tensor rowptr, torch::Tensor col, torch::Tensor X,
                              c10::optional<torch::Tensor> row_scale, bool force_scalar) {
  check_csr(rowptr, col, X);
  const float* scale_ptr = nullptr;
  if (row_scale.has_value()) {
    const auto& s = *row_scale;
    TORCH_CHECK(s.is_cuda() && s.device() == X.device(), "row_scale must be on X's device");
    TORCH_CHECK(s.scalar_type() == torch::kFloat32 && s.dim() == 1 &&
                    s.numel() == rowptr.numel() - 1 && s.is_contiguous(),
                "row_scale must be a contiguous float32 [n] tensor");
    scale_ptr = s.data_ptr<float>();
  }
  return launch<false>(rowptr, col, nullptr, X, scale_ptr, force_scalar);
}

// Same as above with explicit float32 values [nnz] (one per edge).
torch::Tensor spmm_csr_values(torch::Tensor rowptr, torch::Tensor col, torch::Tensor vals,
                              torch::Tensor X, bool force_scalar) {
  check_csr(rowptr, col, X);
  TORCH_CHECK(vals.is_cuda() && vals.device() == X.device(), "vals must be on X's device");
  TORCH_CHECK(vals.scalar_type() == torch::kFloat32 && vals.dim() == 1 &&
                  vals.numel() == col.numel() && vals.is_contiguous(),
              "vals must be a contiguous float32 [nnz] tensor");
  return launch<true>(rowptr, col, vals.data_ptr<float>(), X, nullptr, force_scalar);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("spmm_csr_binary", &spmm_csr_binary,
        "Y = diag(row_scale) * A_pattern * X (CSR32, warp per row)", py::arg("rowptr"),
        py::arg("col"), py::arg("X"), py::arg("row_scale") = py::none(),
        py::arg("force_scalar") = false);
  m.def("spmm_csr_values", &spmm_csr_values,
        "Y = A * X with explicit float32 values (CSR32, warp per row)", py::arg("rowptr"),
        py::arg("col"), py::arg("vals"), py::arg("X"), py::arg("force_scalar") = false);
}
