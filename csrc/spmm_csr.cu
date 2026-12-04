// CSR32 SpMM wrappers (tasks 2.1/2.2/2.8): the shared kernel of spmm_kernel.cuh with
// CsrIndex (col[e], int32). See that header for the work split (ADR-017).
#include "spmm_kernel.cuh"

using namespace spmm_detail;

namespace {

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

}  // namespace

// rowptr int64 [n+1], col int32 [nnz], X float32 [n_cols, F] contiguous,
// row_scale: optional float32 [n]. Returns Y float32 [n, F].
// force_scalar: scalar feature path even if float4 is possible (tests).
// group: lanes per row (0 = auto = 32; 8/16 forced, for tests and the ablation).
// unroll: neighbors per step with all loads in flight (8 default; 1/4 for the ablation).
torch::Tensor spmm_csr_binary(torch::Tensor rowptr, torch::Tensor col, torch::Tensor X,
                              c10::optional<torch::Tensor> row_scale, bool force_scalar,
                              int64_t group, int64_t unroll) {
  check_csr(rowptr, col, X);
  const float* scale_ptr = row_scale_ptr(row_scale, X, rowptr.numel() - 1);
  return launch<CsrIndex, false>(rowptr, CsrIndex{col.data_ptr<int32_t>()}, nullptr, X,
                                 scale_ptr, force_scalar, group, unroll);
}

// Same as above with explicit float32 values [nnz] (one per edge).
torch::Tensor spmm_csr_values(torch::Tensor rowptr, torch::Tensor col, torch::Tensor vals,
                              torch::Tensor X, bool force_scalar, int64_t group, int64_t unroll) {
  check_csr(rowptr, col, X);
  TORCH_CHECK(vals.is_cuda() && vals.device() == X.device(), "vals must be on X's device");
  TORCH_CHECK(vals.scalar_type() == torch::kFloat32 && vals.dim() == 1 &&
                  vals.numel() == col.numel() && vals.is_contiguous(),
              "vals must be a contiguous float32 [nnz] tensor");
  return launch<CsrIndex, true>(rowptr, CsrIndex{col.data_ptr<int32_t>()},
                                vals.data_ptr<float>(), X, nullptr, force_scalar, group, unroll);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("spmm_csr_binary", &spmm_csr_binary,
        "Y = diag(row_scale) * A_pattern * X (CSR32, G lanes per row)", py::arg("rowptr"),
        py::arg("col"), py::arg("X"), py::arg("row_scale") = py::none(),
        py::arg("force_scalar") = false, py::arg("group") = 0, py::arg("unroll") = 8);
  m.def("spmm_csr_values", &spmm_csr_values,
        "Y = A * X with explicit float32 values (CSR32, G lanes per row)", py::arg("rowptr"),
        py::arg("col"), py::arg("vals"), py::arg("X"), py::arg("force_scalar") = false,
        py::arg("group") = 0, py::arg("unroll") = 8);
}
