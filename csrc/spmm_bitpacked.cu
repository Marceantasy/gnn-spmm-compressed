// Bit-packed CSR SpMM (task 3.2) and decode-only kernel (task 3.3), ADR-007.
//
// spmm_bitpacked: the shared kernel of spmm_kernel.cuh with BitIndex, i.e. exactly the
// CSR32 kernel (G lanes per row, warp-uniform loop, ILP) except that lane e decodes its
// column index from the packed stream (two 32-bit loads + shift + 64-bit mask) instead
// of loading col[e]. Binary pattern only (ADR-006): storing a float value per edge would
// cost 4 B/edge and cancel the index compression.
//
// bitunpack: one thread per index, writes int32 columns — isolates the decode cost.
//
// The packed words travel in an int32 tensor (same bits; torch's uint32 support is
// limited) and are reinterpreted as uint32 here.
#include "spmm_kernel.cuh"

using namespace spmm_detail;

namespace {

int64_t words_needed(int64_t nnz, int64_t b) { return (nnz * b + 31) / 32 + 2; }

void check_packed(const torch::Tensor& words, int64_t b, int64_t nnz) {
  TORCH_CHECK(words.is_cuda(), "words must be on CUDA");
  TORCH_CHECK(words.scalar_type() == torch::kInt32, "words must be int32 (uint32 bits)");
  TORCH_CHECK(words.dim() == 1 && words.is_contiguous(), "words must be 1-D contiguous");
  TORCH_CHECK(b >= 1 && b <= 32, "b must be in [1, 32]");
  TORCH_CHECK(nnz >= 0, "nnz must be >= 0");
  TORCH_CHECK(words.numel() >= words_needed(nnz, b),
              "words too short: need ceil(nnz*b/32) + 2 padding words");
}

BitIndex make_index(const torch::Tensor& words, int64_t b) {
  return BitIndex{reinterpret_cast<const uint32_t*>(words.data_ptr<int32_t>()), (int)b,
                  (uint64_t(1) << b) - 1};
}

__global__ void bitunpack_kernel(BitIndex idx, int64_t count, int32_t* __restrict__ out) {
  for (int64_t e = blockIdx.x * (int64_t)blockDim.x + threadIdx.x; e < count;
       e += (int64_t)gridDim.x * blockDim.x) {
    out[e] = idx(e);
  }
}

}  // namespace

// rowptr int64 [n+1] (offsets in edges), words int32 [>= ceil(nnz*b/32)+2] (ADR-007 stream),
// b bits per index, nnz = rowptr[n] (passed to avoid a device->host read),
// X float32 [n_cols, F]; row_scale optional float32 [n]. Returns Y float32 [n, F].
torch::Tensor spmm_bitpacked(torch::Tensor rowptr, torch::Tensor words, int64_t b, int64_t nnz,
                             torch::Tensor X, c10::optional<torch::Tensor> row_scale,
                             bool force_scalar, int64_t group, int64_t unroll) {
  TORCH_CHECK(rowptr.is_cuda() && X.is_cuda(), "tensors must be on CUDA");
  TORCH_CHECK(rowptr.device() == X.device() && words.device() == X.device(), "device mismatch");
  TORCH_CHECK(rowptr.scalar_type() == torch::kInt64, "rowptr must be int64");
  TORCH_CHECK(X.scalar_type() == torch::kFloat32, "X must be float32");
  TORCH_CHECK(rowptr.dim() == 1 && rowptr.numel() >= 1, "rowptr must be 1-D with n+1 entries");
  TORCH_CHECK(X.dim() == 2, "X must be 2-D");
  TORCH_CHECK(rowptr.is_contiguous() && X.is_contiguous(), "rowptr and X must be contiguous");
  check_packed(words, b, nnz);
  // Decoded indices are trusted to lie in [0, X.size(0)) (checked on the host when packing).
  const float* scale_ptr = row_scale_ptr(row_scale, X, rowptr.numel() - 1);
  return launch<BitIndex, false>(rowptr, make_index(words, b), nullptr, X, scale_ptr,
                                 force_scalar, group, unroll);
}

// Decode-only (task 3.3): the first `count` b-bit indices as int32.
torch::Tensor bitunpack(torch::Tensor words, int64_t b, int64_t count) {
  check_packed(words, b, count);
  auto out = torch::empty({count}, words.options());
  if (count == 0) return out;
  const int threads = 256;
  const int64_t blocks = std::min<int64_t>((count + threads - 1) / threads, 65535LL * 8);
  bitunpack_kernel<<<blocks, threads, 0, c10::cuda::getCurrentCUDAStream()>>>(
      make_index(words, b), count, out.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("spmm_bitpacked", &spmm_bitpacked,
        "Y = diag(row_scale) * A_pattern * X with bit-packed column indices (ADR-007)",
        py::arg("rowptr"), py::arg("words"), py::arg("b"), py::arg("nnz"), py::arg("X"),
        py::arg("row_scale") = py::none(), py::arg("force_scalar") = false,
        py::arg("group") = 0, py::arg("unroll") = 8);
  m.def("bitunpack", &bitunpack, "Decode b-bit packed indices to int32 (decode-only)",
        py::arg("words"), py::arg("b"), py::arg("count"));
}
