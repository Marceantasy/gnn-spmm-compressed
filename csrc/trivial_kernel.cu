// Phase-0 smoke test: a trivial kernel compiled through torch.utils.cpp_extension.
// Verifies that nvcc, the -arch flag and the PyTorch extension toolchain work.
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <c10/cuda/CUDAStream.h>

__global__ void axpy_kernel(float a, const float* __restrict__ x,
                            float* __restrict__ y, int64_t n) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i < n) y[i] = a * x[i] + y[i];
}

// y <- a*x + y (in place), float32 CUDA tensors.
torch::Tensor axpy_(double a, torch::Tensor x, torch::Tensor y) {
  TORCH_CHECK(x.is_cuda() && y.is_cuda(), "x, y must be CUDA tensors");
  TORCH_CHECK(x.scalar_type() == torch::kFloat32 && y.scalar_type() == torch::kFloat32,
              "x, y must be float32");
  TORCH_CHECK(x.is_contiguous() && y.is_contiguous(), "x, y must be contiguous");
  TORCH_CHECK(x.numel() == y.numel(), "size mismatch");
  const int64_t n = x.numel();
  if (n == 0) return y;
  const int threads = 256;
  const int64_t blocks = (n + threads - 1) / threads;
  auto stream = c10::cuda::getCurrentCUDAStream();
  axpy_kernel<<<blocks, threads, 0, stream>>>(static_cast<float>(a), x.data_ptr<float>(),
                                              y.data_ptr<float>(), n);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

// Returns the __CUDA_ARCH__ the kernel was actually compiled for (e.g. 860).
__global__ void arch_kernel(int* out) {
#ifdef __CUDA_ARCH__
  *out = __CUDA_ARCH__;
#endif
}

int64_t compiled_arch() {
  auto t = torch::zeros({1}, torch::dtype(torch::kInt32).device(torch::kCUDA));
  arch_kernel<<<1, 1, 0, c10::cuda::getCurrentCUDAStream()>>>(t.data_ptr<int>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return t.item<int>();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("axpy_", &axpy_, "y <- a*x + y (CUDA, float32)");
  m.def("compiled_arch", &compiled_arch, "__CUDA_ARCH__ of the compiled kernel");
}
