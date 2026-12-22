#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

constexpr int kThreads = 256;

__global__ void evaluate_kernel(const std::uint8_t* candidates,
                                const std::uint64_t* inputs,
                                std::int64_t* scores,
                                std::int64_t candidate_count,
                                std::int64_t network_length,
                                std::int64_t input_count) {
  const std::int64_t candidate_index = blockIdx.x;
  if (candidate_index >= candidate_count) {
    return;
  }
  const int thread = threadIdx.x;
  const std::uint8_t* network =
      candidates + candidate_index * network_length * 2;

  std::uint64_t failures = 0;
  std::uint64_t inversions = 0;
  std::uint64_t bad_channels = 0;
  for (std::int64_t input_index = thread; input_index < input_count;
       input_index += blockDim.x) {
    std::uint64_t value = inputs[input_index];
    for (std::int64_t position = 0; position < network_length; ++position) {
      const int left = network[position * 2];
      const int right = network[position * 2 + 1];
      const std::uint64_t left_bit = (value >> left) & 1ULL;
      const std::uint64_t right_bit = (value >> right) & 1ULL;
      if (left_bit == 0 && right_bit != 0) {
        value ^= (1ULL << left) | (1ULL << right);
      }
    }

    if ((value & (value + 1ULL)) == 0) {
      continue;
    }
    ++failures;
    int zeroes = 0;
    for (int wire = 0; wire < 64; ++wire) {
      if ((value >> wire) & 1ULL) {
        inversions += static_cast<std::uint64_t>(zeroes);
      } else {
        ++zeroes;
        if (wire < 63 && ((value >> (wire + 1)) & 1ULL)) {
          bad_channels |= 1ULL << wire;
        }
      }
    }
  }

  __shared__ std::uint64_t shared_failures[kThreads];
  __shared__ std::uint64_t shared_inversions[kThreads];
  __shared__ std::uint64_t shared_bad_channels[kThreads];
  shared_failures[thread] = failures;
  shared_inversions[thread] = inversions;
  shared_bad_channels[thread] = bad_channels;
  __syncthreads();
  for (int offset = kThreads / 2; offset > 0; offset >>= 1) {
    if (thread < offset) {
      shared_failures[thread] += shared_failures[thread + offset];
      shared_inversions[thread] += shared_inversions[thread + offset];
      shared_bad_channels[thread] |= shared_bad_channels[thread + offset];
    }
    __syncthreads();
  }
  if (thread == 0) {
    scores[candidate_index * 3] =
        static_cast<std::int64_t>(shared_failures[0]);
    scores[candidate_index * 3 + 1] =
        static_cast<std::int64_t>(shared_inversions[0]);
    scores[candidate_index * 3 + 2] =
        static_cast<std::int64_t>(shared_bad_channels[0]);
  }
}

}  // namespace

torch::Tensor evaluate_large_n_cuda(torch::Tensor candidates,
                                    torch::Tensor inputs) {
  TORCH_CHECK(candidates.scalar_type() == torch::kUInt8,
              "candidates must have dtype uint8");
  TORCH_CHECK(inputs.scalar_type() == torch::kUInt64,
              "inputs must have dtype uint64");
  TORCH_CHECK(candidates.dim() == 3 && candidates.size(2) == 2,
              "candidates must have shape [population, length, 2]");
  TORCH_CHECK(inputs.dim() == 1, "inputs must have shape [count]");
  TORCH_CHECK(candidates.is_contiguous(), "candidates must be contiguous");
  TORCH_CHECK(inputs.is_contiguous(), "inputs must be contiguous");
  TORCH_CHECK(candidates.size(0) <= 2147483647,
              "candidate population is too large for the CUDA grid");

  c10::cuda::CUDAGuard device_guard(candidates.device());
  auto scores = torch::zeros(
      {candidates.size(0), 3},
      candidates.options().dtype(torch::kInt64));
  evaluate_kernel<<<static_cast<unsigned int>(candidates.size(0)), kThreads,
                    0, at::cuda::getDefaultCUDAStream()>>>(
      candidates.data_ptr<std::uint8_t>(),
      inputs.data_ptr<std::uint64_t>(),
      scores.data_ptr<std::int64_t>(),
      candidates.size(0),
      candidates.size(1),
      inputs.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return scores;
}
