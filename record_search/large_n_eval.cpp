#include <torch/extension.h>

torch::Tensor evaluate_large_n_cuda(torch::Tensor candidates,
                                    torch::Tensor inputs);

torch::Tensor evaluate_large_n(torch::Tensor candidates,
                               torch::Tensor inputs) {
  TORCH_CHECK(candidates.is_cuda(), "candidates must be on CUDA");
  TORCH_CHECK(inputs.is_cuda(), "inputs must be on CUDA");
  return evaluate_large_n_cuda(candidates, inputs);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
  module.def("evaluate", &evaluate_large_n,
             "Evaluate fixed-length networks on explicit 64-bit inputs");
}
