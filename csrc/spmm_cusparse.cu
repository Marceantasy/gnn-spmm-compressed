// cuSPARSE SpMM baseline (task 2.3): Y = A * X with explicit float32 values.
//
// Generic API (cusparseSpMM) with CSR, X and Y row-major. cuSPARSE requires
// the row-offset and column-index types to match, so rowptr is passed as
// int32 (the caller converts it once; nnz < 2^31). The handle is torch's
// (already bound to the current stream). Per call: descriptors, bufferSize,
// workspace from torch's caching allocator, SpMM. No cusparseSpMM_preprocess.
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAStream.h>
#include <cusparse.h>

#define CUSPARSE_CHECK(expr)                                                        \
  do {                                                                              \
    cusparseStatus_t _st = (expr);                                                  \
    TORCH_CHECK(_st == CUSPARSE_STATUS_SUCCESS, "cuSPARSE error in " #expr ": ",   \
                cusparseGetErrorString(_st));                                       \
  } while (0)

namespace {

cusparseSpMMAlg_t to_alg(int64_t alg) {
  switch (alg) {
    case 0: return CUSPARSE_SPMM_ALG_DEFAULT;
    case 1: return CUSPARSE_SPMM_CSR_ALG1;
    case 2: return CUSPARSE_SPMM_CSR_ALG2;
    case 3: return CUSPARSE_SPMM_CSR_ALG3;
    default: TORCH_CHECK(false, "alg must be 0 (default), 1, 2 or 3 (CSR_ALG1..3)");
  }
  return CUSPARSE_SPMM_ALG_DEFAULT;
}

}  // namespace

// rowptr int32 [n+1], col int32 [nnz], vals float32 [nnz], X float32 [n_cols, F] row-major.
torch::Tensor spmm_cusparse(torch::Tensor rowptr, torch::Tensor col, torch::Tensor vals,
                            torch::Tensor X, int64_t alg) {
  TORCH_CHECK(rowptr.is_cuda() && col.is_cuda() && vals.is_cuda() && X.is_cuda(),
              "tensors must be on CUDA");
  TORCH_CHECK(rowptr.device() == X.device() && col.device() == X.device() &&
                  vals.device() == X.device(),
              "device mismatch");
  TORCH_CHECK(rowptr.scalar_type() == torch::kInt32, "rowptr must be int32 for cuSPARSE");
  TORCH_CHECK(col.scalar_type() == torch::kInt32, "col must be int32");
  TORCH_CHECK(vals.scalar_type() == torch::kFloat32, "vals must be float32");
  TORCH_CHECK(X.scalar_type() == torch::kFloat32, "X must be float32");
  TORCH_CHECK(rowptr.dim() == 1 && rowptr.numel() >= 1 && col.dim() == 1 && X.dim() == 2,
              "bad shapes");
  TORCH_CHECK(vals.numel() == col.numel(), "vals and col must have the same length");
  TORCH_CHECK(rowptr.is_contiguous() && col.is_contiguous() && vals.is_contiguous() &&
                  X.is_contiguous(),
              "inputs must be contiguous");
  const cusparseSpMMAlg_t calg = to_alg(alg);

  const int64_t n = rowptr.numel() - 1;
  const int64_t ncols = X.size(0);
  const int64_t F = X.size(1);
  const int64_t nnz = col.numel();
  if (n == 0 || F == 0) return torch::empty({n, F}, X.options());
  if (nnz == 0) return torch::zeros({n, F}, X.options());

  auto Y = torch::empty({n, F}, X.options());
  cusparseHandle_t handle = at::cuda::getCurrentCUDASparseHandle();

  cusparseSpMatDescr_t matA;
  cusparseDnMatDescr_t matX, matY;
  CUSPARSE_CHECK(cusparseCreateCsr(&matA, n, ncols, nnz, rowptr.data_ptr<int32_t>(),
                                   col.data_ptr<int32_t>(), vals.data_ptr<float>(),
                                   CUSPARSE_INDEX_32I, CUSPARSE_INDEX_32I,
                                   CUSPARSE_INDEX_BASE_ZERO, CUDA_R_32F));
  CUSPARSE_CHECK(cusparseCreateDnMat(&matX, ncols, F, F, X.data_ptr<float>(), CUDA_R_32F,
                                     CUSPARSE_ORDER_ROW));
  CUSPARSE_CHECK(cusparseCreateDnMat(&matY, n, F, F, Y.data_ptr<float>(), CUDA_R_32F,
                                     CUSPARSE_ORDER_ROW));
  const float alpha = 1.0f, beta = 0.0f;
  size_t bytes = 0;
  CUSPARSE_CHECK(cusparseSpMM_bufferSize(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                                         CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matX,
                                         &beta, matY, CUDA_R_32F, calg, &bytes));
  auto workspace = torch::empty({(int64_t)std::max<size_t>(bytes, 1)},
                                X.options().dtype(torch::kUInt8));
  CUSPARSE_CHECK(cusparseSpMM(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                              CUSPARSE_OPERATION_NON_TRANSPOSE, &alpha, matA, matX, &beta, matY,
                              CUDA_R_32F, calg, workspace.data_ptr()));
  CUSPARSE_CHECK(cusparseDestroySpMat(matA));
  CUSPARSE_CHECK(cusparseDestroyDnMat(matX));
  CUSPARSE_CHECK(cusparseDestroyDnMat(matY));
  return Y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("spmm_cusparse", &spmm_cusparse,
        "Y = A * X via cusparseSpMM (CSR int32, row-major dense). alg: 0 default, 1-3 CSR_ALG1-3",
        py::arg("rowptr"), py::arg("col"), py::arg("vals"), py::arg("X"), py::arg("alg") = 0);
}
