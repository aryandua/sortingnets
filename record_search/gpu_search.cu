#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace {

#ifndef SORTINGNET_INPUTS
#define SORTINGNET_INPUTS 14
#endif

#ifndef SORTINGNET_LENGTH
#define SORTINGNET_LENGTH 50
#endif

constexpr int kInputs = SORTINGNET_INPUTS;
constexpr int kNetworkLength = SORTINGNET_LENGTH;
constexpr int kInputCount = 1 << kInputs;
constexpr int kWords = kInputCount / 64;
constexpr int kComparatorCount = kInputs * (kInputs - 1) / 2;
// The extra identity symbol is used only by --parent-walk to represent one
// deleted comparator while the fixed-width GPU kernel evaluates the
// resulting target-length child.
constexpr int kIdentityComparator = kComparatorCount;
constexpr int kComparatorAlphabetSize = kComparatorCount + 1;
// A block evaluates one network.  Up through n=16 there is one input word
// per thread; for larger n each thread walks multiple independent words.
// Keeping wire values in registers removes the old kInputs*kWords dynamic
// shared-memory limit and makes n=17+ exact evaluation possible.
constexpr int kThreads =
    kWords < 1024 ? kWords : (kInputs <= 18 ? 1024 : 512);
constexpr int kWarps = (kThreads + 31) / 32;

static_assert(kInputCount % 64 == 0,
              "the kernel requires a whole number of 64-bit words");
static_assert(kThreads <= 1024, "CUDA blocks support at most 1024 threads");

using Candidate = std::array<std::uint8_t, kNetworkLength>;

struct Score {
  std::uint32_t failing_inputs;
  std::uint32_t inversion_events;
  std::uint32_t bad_channels;
  std::uint32_t reserved;
  std::uint64_t failure_hash;
  std::uint64_t behavior_hash;
  std::uint64_t bad_pair_mask_low;
  std::uint64_t bad_pair_mask_high;
};

struct Individual {
  Candidate candidate;
  Score score;
};

enum class Objective {
  kFailingInputs,
  kInversionEvents,
};

struct Options {
  std::filesystem::path seeds;
  std::filesystem::path candidates;
  std::filesystem::path output = "run";
  std::filesystem::path resume;
  int candidate_index = -1;
  std::size_t population = 8192;
  std::size_t batch = 131072;
  std::uint64_t generations = 0;
  std::uint64_t random_seed =
      0x5eed00ULL + static_cast<std::uint64_t>(kInputs);
  std::uint64_t checkpoint_every = 25;
  std::size_t intensify_centers = 4;
  std::uint32_t intensify_max_failures = 16;
  std::vector<int> radius2_positions;
  std::size_t radius3_centers = 0;
  int radius3_start = -1;
  int radius3_stop = -1;
  std::vector<int> radius3_positions;
  std::filesystem::path radius3_action_pools;
  std::size_t radius4_centers = 0;
  std::filesystem::path radius4_action_pools;
  std::size_t radius5_centers = 0;
  std::filesystem::path radius5_action_pools;
  std::size_t radius6_centers = 0;
  std::filesystem::path radius6_action_pools;
  int contraction_block = 0;
  int contraction_start = -1;
  int contraction_stop = -1;
  Objective objective = Objective::kFailingInputs;
  bool exhaustive_radius1 = true;
  bool genotype_centers = false;
  bool parent_walk = false;
  std::size_t parent_contract_samples = 0;
  std::size_t parent_guided_samples = 0;
  std::uint64_t parent_broad_every = 0;
  std::uint32_t parent_archive_failures = 3;
};

using Radius3ActionPool = std::pair<int, std::vector<int>>;

std::vector<Radius3ActionPool> load_radius3_action_pools(
    const std::filesystem::path& path);

std::array<std::uint8_t, kComparatorAlphabetSize> g_left{};
std::array<std::uint8_t, kComparatorAlphabetSize> g_right{};
int g_pair_to_id[kInputs][kInputs];
volatile std::sig_atomic_t g_stop_requested = 0;
Objective g_objective = Objective::kFailingInputs;

#if SORTINGNET_INPUTS <= 15
__constant__ std::uint64_t c_initial_wires[kInputs * kWords];
#endif
__constant__ std::uint8_t c_left[kComparatorAlphabetSize];
__constant__ std::uint8_t c_right[kComparatorAlphabetSize];

__device__ __forceinline__ std::uint64_t mix64(std::uint64_t value) {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

#if SORTINGNET_INPUTS > 15
__device__ __forceinline__ std::uint64_t initial_wire_word(
    int wire, int word) {
  switch (wire) {
    case 0:
      return 0xaaaaaaaaaaaaaaaaULL;
    case 1:
      return 0xccccccccccccccccULL;
    case 2:
      return 0xf0f0f0f0f0f0f0f0ULL;
    case 3:
      return 0xff00ff00ff00ff00ULL;
    case 4:
      return 0xffff0000ffff0000ULL;
    case 5:
      return 0xffffffff00000000ULL;
    default:
      return ((word >> (wire - 6)) & 1) != 0
                 ? ~std::uint64_t{0}
                 : std::uint64_t{0};
  }
}
#endif

void check_cuda(cudaError_t result, const char* expression, const char* file,
                int line) {
  if (result != cudaSuccess) {
    std::ostringstream message;
    message << file << ':' << line << ": " << expression
            << " failed: " << cudaGetErrorString(result);
    throw std::runtime_error(message.str());
  }
}

#define CUDA_CHECK(expression) \
  check_cuda((expression), #expression, __FILE__, __LINE__)

__global__ void score_networks_kernel(const std::uint8_t* candidates,
                                      Score* scores,
                                      std::size_t candidate_count) {
  const std::size_t candidate_index = blockIdx.x;
  if (candidate_index >= candidate_count) {
    return;
  }

  const int thread = threadIdx.x;
  __shared__ std::uint32_t warp_failures[kWarps];
  __shared__ std::uint32_t warp_inversions[kWarps];
  __shared__ std::uint32_t warp_bad_channels[kWarps];
  __shared__ std::uint64_t warp_failure_hashes[kWarps];
  __shared__ std::uint64_t warp_behavior_hashes[kWarps];
  __shared__ std::uint64_t warp_bad_pairs_low[kWarps];
  __shared__ std::uint64_t warp_bad_pairs_high[kWarps];

  std::uint32_t failures = 0;
  std::uint32_t inversion_events = 0;
  std::uint32_t bad_channels = 0;
  std::uint64_t failure_hash = 0;
  std::uint64_t behavior_hash = 0;
  std::uint64_t bad_pair_mask_low = 0;
  std::uint64_t bad_pair_mask_high = 0;
  const std::uint8_t* network =
      candidates + candidate_index * kNetworkLength;

  for (int word = thread; word < kWords; word += blockDim.x) {
    std::uint64_t wires[kInputs];
#pragma unroll
    for (int wire = 0; wire < kInputs; ++wire) {
#if SORTINGNET_INPUTS <= 15
      wires[wire] = c_initial_wires[wire * kWords + word];
#else
      wires[wire] = initial_wire_word(wire, word);
#endif
    }

    // Input words are independent.  A thread can therefore score several
    // words serially without communicating until the final block reduction.
#pragma unroll 1
    for (int position = 0; position < kNetworkLength; ++position) {
      const std::uint8_t comparator = network[position];
      const int left = c_left[comparator];
      const int right = c_right[comparator];
      const std::uint64_t old_left = wires[left];
      const std::uint64_t old_right = wires[right];
      // This is the orientation used by sorting_network_env.py.
      wires[left] = old_left | old_right;
      wires[right] = old_left & old_right;
    }

    std::uint64_t failing_mask = 0;
    int comparator_id = 0;
#pragma unroll
    for (int left = 0; left < kInputs - 1; ++left) {
      const std::uint64_t adjacent_bad =
          (~wires[left]) & wires[left + 1];
      failing_mask |= adjacent_bad;
      if (adjacent_bad != 0) {
        bad_channels |= 1u << left;
      }
#pragma unroll
      for (int right = left + 1; right < kInputs; ++right) {
        const std::uint64_t bad = (~wires[left]) & wires[right];
        inversion_events += __popcll(bad);
        if (bad != 0) {
          if (comparator_id < 64) {
            bad_pair_mask_low |= std::uint64_t{1} << comparator_id;
          } else {
            bad_pair_mask_high |=
                std::uint64_t{1} << (comparator_id - 64);
          }
        }
        ++comparator_id;
      }
    }

    failures += __popcll(failing_mask);
    if (failing_mask != 0) {
      failure_hash ^=
          mix64(failing_mask ^
                (0x9e3779b97f4a7c15ULL *
                 static_cast<std::uint64_t>(word + 1)));
    }
    std::uint64_t word_behavior_hash =
        mix64(static_cast<std::uint64_t>(word + 1));
#pragma unroll
    for (int wire = 0; wire < kInputs; ++wire) {
      word_behavior_hash = mix64(
          word_behavior_hash ^ wires[wire] ^
          (0xd6e8feb86659fd93ULL *
           static_cast<std::uint64_t>(wire + 1)));
    }
    behavior_hash ^= word_behavior_hash;
  }

  const unsigned full_mask = 0xffffffffu;
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    failures += __shfl_down_sync(full_mask, failures, offset);
    inversion_events +=
        __shfl_down_sync(full_mask, inversion_events, offset);
    bad_channels |=
        __shfl_down_sync(full_mask, bad_channels, offset);
    failure_hash ^=
        __shfl_down_sync(full_mask, failure_hash, offset);
    behavior_hash ^=
        __shfl_down_sync(full_mask, behavior_hash, offset);
    bad_pair_mask_low |=
        __shfl_down_sync(full_mask, bad_pair_mask_low, offset);
    bad_pair_mask_high |=
        __shfl_down_sync(full_mask, bad_pair_mask_high, offset);
  }

  const int lane = thread & 31;
  const int warp = thread >> 5;
  if (lane == 0) {
    warp_failures[warp] = failures;
    warp_inversions[warp] = inversion_events;
    warp_bad_channels[warp] = bad_channels;
    warp_failure_hashes[warp] = failure_hash;
    warp_behavior_hashes[warp] = behavior_hash;
    warp_bad_pairs_low[warp] = bad_pair_mask_low;
    warp_bad_pairs_high[warp] = bad_pair_mask_high;
  }
  __syncthreads();

  if (warp == 0) {
    failures = lane < kWarps ? warp_failures[lane] : 0;
    inversion_events = lane < kWarps ? warp_inversions[lane] : 0;
    bad_channels = lane < kWarps ? warp_bad_channels[lane] : 0;
    failure_hash = lane < kWarps ? warp_failure_hashes[lane] : 0;
    behavior_hash = lane < kWarps ? warp_behavior_hashes[lane] : 0;
    bad_pair_mask_low =
        lane < kWarps ? warp_bad_pairs_low[lane] : 0;
    bad_pair_mask_high =
        lane < kWarps ? warp_bad_pairs_high[lane] : 0;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
      failures += __shfl_down_sync(full_mask, failures, offset);
      inversion_events +=
          __shfl_down_sync(full_mask, inversion_events, offset);
      bad_channels |=
          __shfl_down_sync(full_mask, bad_channels, offset);
      failure_hash ^=
          __shfl_down_sync(full_mask, failure_hash, offset);
      behavior_hash ^=
          __shfl_down_sync(full_mask, behavior_hash, offset);
      bad_pair_mask_low |=
          __shfl_down_sync(full_mask, bad_pair_mask_low, offset);
      bad_pair_mask_high |=
          __shfl_down_sync(full_mask, bad_pair_mask_high, offset);
    }
    if (lane == 0) {
      scores[candidate_index] = {
          failures, inversion_events, bad_channels, 0,
          failure_hash, behavior_hash,
          bad_pair_mask_low, bad_pair_mask_high};
    }
  }
}

bool score_less(const Score& left, const Score& right) {
  if (g_objective == Objective::kInversionEvents) {
    if (left.inversion_events != right.inversion_events) {
      return left.inversion_events < right.inversion_events;
    }
    return left.failing_inputs < right.failing_inputs;
  }
  if (left.failing_inputs != right.failing_inputs) {
    return left.failing_inputs < right.failing_inputs;
  }
  return left.inversion_events < right.inversion_events;
}

bool score_equal(const Score& left, const Score& right) {
  return left.failing_inputs == right.failing_inputs &&
         left.inversion_events == right.inversion_events;
}

bool individual_less(const Individual& left, const Individual& right) {
  if (!score_equal(left.score, right.score)) {
    return score_less(left.score, right.score);
  }
  return left.candidate < right.candidate;
}

struct CandidateHash {
  std::size_t operator()(const Candidate& candidate) const noexcept {
    std::uint64_t hash = 1469598103934665603ULL;
    for (std::uint8_t value : candidate) {
      hash ^= value;
      hash *= 1099511628211ULL;
    }
    return static_cast<std::size_t>(hash);
  }
};

Candidate mirror_candidate(const Candidate& candidate) {
  Candidate mirror{};
  for (int position = 0; position < kNetworkLength; ++position) {
    const int old_id = candidate[position];
    const int left = kInputs - 1 - g_right[old_id];
    const int right = kInputs - 1 - g_left[old_id];
    mirror[position] =
        static_cast<std::uint8_t>(g_pair_to_id[left][right]);
  }
  return mirror;
}

Candidate canonical_mirror_candidate(const Candidate& candidate) {
  Candidate mirror = mirror_candidate(candidate);
  return std::min(candidate, mirror);
}

class GpuEvaluator {
 public:
  explicit GpuEvaluator(std::size_t capacity) : capacity_(capacity) {
#if SORTINGNET_INPUTS <= 15
    std::vector<std::uint64_t> initial(kInputs * kWords);
    for (int wire = 0; wire < kInputs; ++wire) {
      for (int word = 0; word < kWords; ++word) {
        std::uint64_t bits = 0;
        for (int bit = 0; bit < 64; ++bit) {
          const int input = word * 64 + bit;
          if ((input >> wire) & 1) {
            bits |= std::uint64_t{1} << bit;
          }
        }
        initial[wire * kWords + word] = bits;
      }
    }

    CUDA_CHECK(cudaMemcpyToSymbol(c_initial_wires, initial.data(),
                                  initial.size() * sizeof(initial[0])));
#endif
    CUDA_CHECK(cudaMemcpyToSymbol(c_left, g_left.data(), g_left.size()));
    CUDA_CHECK(cudaMemcpyToSymbol(c_right, g_right.data(), g_right.size()));
    CUDA_CHECK(cudaMalloc(&device_candidates_,
                          capacity_ * sizeof(Candidate)));
    CUDA_CHECK(cudaMalloc(&device_scores_, capacity_ * sizeof(Score)));
    CUDA_CHECK(cudaEventCreate(&start_));
    CUDA_CHECK(cudaEventCreate(&finish_));
  }

  GpuEvaluator(const GpuEvaluator&) = delete;
  GpuEvaluator& operator=(const GpuEvaluator&) = delete;

  ~GpuEvaluator() {
    cudaEventDestroy(start_);
    cudaEventDestroy(finish_);
    cudaFree(device_candidates_);
    cudaFree(device_scores_);
  }

  std::pair<std::vector<Score>, float> evaluate(
      const std::vector<Candidate>& candidates) {
    if (candidates.empty()) {
      return {{}, 0.0f};
    }
    if (candidates.size() > capacity_) {
      throw std::runtime_error("GPU evaluator batch exceeds its capacity");
    }
    CUDA_CHECK(cudaMemcpy(device_candidates_, candidates.data(),
                          candidates.size() * sizeof(Candidate),
                          cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaEventRecord(start_));
    score_networks_kernel<<<static_cast<unsigned>(candidates.size()), kThreads>>>(
        device_candidates_, device_scores_, candidates.size());
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(finish_));
    CUDA_CHECK(cudaEventSynchronize(finish_));

    float milliseconds = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&milliseconds, start_, finish_));
    std::vector<Score> scores(candidates.size());
    CUDA_CHECK(cudaMemcpy(scores.data(), device_scores_,
                          scores.size() * sizeof(Score),
                          cudaMemcpyDeviceToHost));
    return {std::move(scores), milliseconds};
  }

 private:
  std::size_t capacity_;
  std::uint8_t* device_candidates_ = nullptr;
  Score* device_scores_ = nullptr;
  cudaEvent_t start_{};
  cudaEvent_t finish_{};
};

void initialize_comparators() {
  std::fill(&g_pair_to_id[0][0],
            &g_pair_to_id[0][0] + kInputs * kInputs, -1);
  int id = 0;
  for (int left = 0; left < kInputs; ++left) {
    for (int right = left + 1; right < kInputs; ++right) {
      g_left[id] = static_cast<std::uint8_t>(left);
      g_right[id] = static_cast<std::uint8_t>(right);
      g_pair_to_id[left][right] = id;
      g_pair_to_id[right][left] = id;
      ++id;
    }
  }
  // Comparing a wire with itself is an exact identity operation.
  g_left[kIdentityComparator] = 0;
  g_right[kIdentityComparator] = 0;
}

std::vector<unsigned> extract_unsigned_integers(const std::string& text) {
  std::vector<unsigned> numbers;
  std::size_t position = 0;
  while (position < text.size()) {
    if (text[position] < '0' || text[position] > '9') {
      ++position;
      continue;
    }
    unsigned value = 0;
    while (position < text.size() && text[position] >= '0' &&
           text[position] <= '9') {
      value = value * 10 + static_cast<unsigned>(text[position] - '0');
      ++position;
    }
    numbers.push_back(value);
  }
  return numbers;
}

using SeedNetwork = std::array<std::uint8_t, kNetworkLength + 1>;

std::vector<SeedNetwork> load_seed_networks(
    const std::filesystem::path& path, bool add_mirrors = true) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("cannot open seed file: " + path.string());
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  const std::string text = buffer.str();
  std::vector<SeedNetwork> seeds;
  std::size_t search_position = 0;
  while (true) {
    const std::size_t actions_key =
        text.find("\"actions\"", search_position);
    if (actions_key == std::string::npos) {
      break;
    }
    const std::size_t opening = text.find('[', actions_key);
    if (opening == std::string::npos) {
      throw std::runtime_error("actions field has no opening bracket");
    }
    int depth = 0;
    std::size_t closing = opening;
    for (; closing < text.size(); ++closing) {
      if (text[closing] == '[') {
        ++depth;
      } else if (text[closing] == ']') {
        --depth;
        if (depth == 0) {
          break;
        }
      }
    }
    if (closing == text.size()) {
      throw std::runtime_error("unterminated actions field in seed JSON");
    }
    const std::vector<unsigned> numbers = extract_unsigned_integers(
        text.substr(opening, closing - opening + 1));
    if (numbers.size() != 2 * (kNetworkLength + 1)) {
      throw std::runtime_error(
        "seed actions field has the wrong comparator count");
    }
    SeedNetwork network{};
    for (int position = 0; position < kNetworkLength + 1; ++position) {
      unsigned left = numbers[2 * position];
      unsigned right = numbers[2 * position + 1];
      if (left >= kInputs || right >= kInputs || left == right) {
        throw std::runtime_error("invalid comparator in seed JSON");
      }
      if (left > right) {
        std::swap(left, right);
      }
      network[position] =
          static_cast<std::uint8_t>(g_pair_to_id[left][right]);
    }
    seeds.push_back(network);
    search_position = closing + 1;
  }
  if (seeds.empty()) {
    throw std::runtime_error("seed JSON contains no actions fields");
  }

  if (add_mirrors) {
    const std::size_t original_count = seeds.size();
    for (std::size_t index = 0; index < original_count; ++index) {
      SeedNetwork mirror{};
      for (int position = 0; position < kNetworkLength + 1;
           ++position) {
        const int old_id = seeds[index][position];
        const int left = kInputs - 1 - g_right[old_id];
        const int right = kInputs - 1 - g_left[old_id];
        mirror[position] =
            static_cast<std::uint8_t>(g_pair_to_id[left][right]);
      }
      seeds.push_back(mirror);
    }
  }

  std::sort(seeds.begin(), seeds.end());
  seeds.erase(std::unique(seeds.begin(), seeds.end()), seeds.end());
  return seeds;
}

std::vector<Candidate> load_target_candidates(
    const std::filesystem::path& path, int candidate_index,
    bool add_mirrors = true) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error(
        "cannot open candidate file: " + path.string());
  }
  std::ostringstream buffer;
  buffer << input.rdbuf();
  const std::string text = buffer.str();
  std::vector<Candidate> candidates;
  std::size_t search_position = 0;
  while (true) {
    const std::size_t actions_key =
        text.find("\"actions\"", search_position);
    if (actions_key == std::string::npos) {
      break;
    }
    const std::size_t opening = text.find('[', actions_key);
    if (opening == std::string::npos) {
      throw std::runtime_error("actions field has no opening bracket");
    }
    int depth = 0;
    std::size_t closing = opening;
    for (; closing < text.size(); ++closing) {
      if (text[closing] == '[') {
        ++depth;
      } else if (text[closing] == ']') {
        --depth;
        if (depth == 0) {
          break;
        }
      }
    }
    if (closing == text.size()) {
      throw std::runtime_error(
          "unterminated actions field in candidate JSON");
    }
    const std::vector<unsigned> numbers = extract_unsigned_integers(
        text.substr(opening, closing - opening + 1));
    if (numbers.size() != 2 * kNetworkLength) {
      throw std::runtime_error(
          "candidate actions field has the wrong comparator count");
    }
    Candidate network{};
    for (int position = 0; position < kNetworkLength; ++position) {
      unsigned left = numbers[2 * position];
      unsigned right = numbers[2 * position + 1];
      if (left >= kInputs || right >= kInputs || left == right) {
        throw std::runtime_error(
            "invalid comparator in candidate JSON");
      }
      if (left > right) {
        std::swap(left, right);
      }
      network[position] =
          static_cast<std::uint8_t>(g_pair_to_id[left][right]);
    }
    candidates.push_back(network);
    search_position = closing + 1;
  }
  if (candidates.empty()) {
    throw std::runtime_error(
        "candidate JSON contains no actions fields");
  }
  if (candidate_index >= 0) {
    if (candidate_index >= static_cast<int>(candidates.size())) {
      throw std::runtime_error(
          "--candidate-index is outside the candidate corpus");
    }
    const Candidate selected = candidates[candidate_index];
    candidates.assign(1, selected);
  }

  if (add_mirrors) {
    const std::size_t original_count = candidates.size();
    for (std::size_t index = 0; index < original_count; ++index) {
      candidates.push_back(mirror_candidate(candidates[index]));
    }
  }
  std::sort(candidates.begin(), candidates.end());
  candidates.erase(
      std::unique(candidates.begin(), candidates.end()),
      candidates.end());
  return candidates;
}

Candidate delete_position(const SeedNetwork& seed, int deleted) {
  Candidate result{};
  int output = 0;
  for (int input = 0; input < kNetworkLength + 1; ++input) {
    if (input != deleted) {
      result[output++] = seed[input];
    }
  }
  return result;
}

std::vector<Candidate> make_deletion_bases(
    const std::vector<SeedNetwork>& seeds) {
  std::unordered_set<Candidate, CandidateHash> unique;
  unique.reserve(seeds.size() * (kNetworkLength + 1));
  for (const SeedNetwork& seed : seeds) {
    for (int deleted = 0; deleted < kNetworkLength + 1; ++deleted) {
      unique.insert(delete_position(seed, deleted));
    }
  }
  return std::vector<Candidate>(unique.begin(), unique.end());
}

std::string candidate_actions_json(const Candidate& candidate) {
  std::ostringstream output;
  output << "[\n";
  for (int position = 0; position < kNetworkLength; ++position) {
    const int id = candidate[position];
    output << "    [" << static_cast<int>(g_left[id]) << ", "
           << static_cast<int>(g_right[id]) << "]";
    output << (position + 1 == kNetworkLength ? "\n" : ",\n");
  }
  output << "  ]";
  return output.str();
}

std::string parent_child_actions_json(const Candidate& candidate) {
  std::ostringstream output;
  output << "[\n";
  int emitted = 0;
  for (int position = 0; position < kNetworkLength; ++position) {
    const int id = candidate[position];
    if (id == kIdentityComparator) {
      continue;
    }
    if (emitted > 0) {
      output << ",\n";
    }
    output << "    [" << static_cast<int>(g_left[id]) << ", "
           << static_cast<int>(g_right[id]) << "]";
    ++emitted;
  }
  output << "\n  ]";
  if (emitted != kNetworkLength - 1) {
    throw std::runtime_error(
        "parent-walk child does not contain exactly one deletion");
  }
  return output.str();
}

void atomic_write(const std::filesystem::path& path,
                  const std::string& contents) {
  const std::filesystem::path temporary =
      path.string() + ".tmp";
  {
    std::ofstream output(temporary, std::ios::trunc);
    if (!output) {
      throw std::runtime_error("cannot write " + temporary.string());
    }
    output << contents;
    output.flush();
    if (!output) {
      throw std::runtime_error("failed while writing " + temporary.string());
    }
  }
  std::filesystem::rename(temporary, path);
}

void write_best(const std::filesystem::path& output_directory,
                const Individual& best, std::uint64_t generation,
                const std::string& phase, std::uint64_t evaluated) {
  std::ostringstream json;
  json << "{\n"
       << "  \"n\": " << kInputs << ",\n"
       << "  \"length\": " << kNetworkLength << ",\n"
       << "  \"valid\": "
       << (best.score.failing_inputs == 0 ? "true" : "false") << ",\n"
       << "  \"failing_input_count\": " << best.score.failing_inputs << ",\n"
       << "  \"inversion_events\": " << best.score.inversion_events << ",\n"
       << "  \"bad_channel_mask\": " << best.score.bad_channels << ",\n"
       << "  \"failure_hash\": " << best.score.failure_hash << ",\n"
       << "  \"behavior_hash\": " << best.score.behavior_hash << ",\n"
       << "  \"bad_pair_mask_low\": "
       << best.score.bad_pair_mask_low << ",\n"
       << "  \"bad_pair_mask_high\": "
       << best.score.bad_pair_mask_high << ",\n"
       << "  \"generation\": " << generation << ",\n"
       << "  \"phase\": \"" << phase << "\",\n"
       << "  \"candidates_evaluated\": " << evaluated << ",\n"
       << "  \"actions\": " << candidate_actions_json(best.candidate) << "\n"
       << "}\n";
  atomic_write(output_directory / "best_candidate.json", json.str());
}

void write_parent_child(
    const std::filesystem::path& output_directory,
    const Individual& best, std::uint64_t generation,
    const std::string& phase, std::uint64_t evaluated) {
  std::ostringstream json;
  json << "{\n"
       << "  \"n\": " << kInputs << ",\n"
       << "  \"length\": " << (kNetworkLength - 1) << ",\n"
       << "  \"valid\": "
       << (best.score.failing_inputs == 0 ? "true" : "false") << ",\n"
       << "  \"failing_input_count\": " << best.score.failing_inputs
       << ",\n"
       << "  \"inversion_events\": " << best.score.inversion_events
       << ",\n"
       << "  \"generation\": " << generation << ",\n"
       << "  \"phase\": \"" << phase << "\",\n"
       << "  \"candidates_evaluated\": " << evaluated << ",\n"
       << "  \"actions\": "
       << parent_child_actions_json(best.candidate) << "\n"
       << "}\n";
  atomic_write(output_directory / "best_candidate.json", json.str());
}

void write_status(const std::filesystem::path& output_directory,
                  const Individual& best, std::uint64_t generation,
                  const std::string& phase, std::uint64_t evaluated,
                  double elapsed_seconds, double kernel_seconds) {
  std::ostringstream json;
  json << "{\n"
       << "  \"phase\": \"" << phase << "\",\n"
       << "  \"generation\": " << generation << ",\n"
       << "  \"candidates_evaluated\": " << evaluated << ",\n"
       << "  \"elapsed_seconds\": " << std::fixed << std::setprecision(3)
       << elapsed_seconds << ",\n"
       << "  \"gpu_kernel_seconds\": " << kernel_seconds << ",\n"
       << "  \"end_to_end_candidates_per_second\": "
       << (elapsed_seconds > 0.0 ? evaluated / elapsed_seconds : 0.0) << ",\n"
       << "  \"best_failing_input_count\": "
       << best.score.failing_inputs << ",\n"
       << "  \"best_inversion_events\": "
       << best.score.inversion_events << ",\n"
       << "  \"best_bad_channel_mask\": "
       << best.score.bad_channels << "\n"
       << "}\n";
  atomic_write(output_directory / "status.json", json.str());
}

void save_checkpoint(const std::filesystem::path& path,
                     std::uint64_t generation,
                     const std::mt19937_64& random,
                     const std::vector<Individual>& population) {
  std::ostringstream output;
  output << "SORTINGNETS_CHECKPOINT_V3\n";
  output << generation << '\n';
  output << random << '\n';
  output << population.size() << '\n';
  for (const Individual& individual : population) {
    output << individual.score.failing_inputs << ' '
           << individual.score.inversion_events << ' '
           << individual.score.bad_channels << ' '
           << individual.score.failure_hash << ' '
           << individual.score.behavior_hash << ' '
           << individual.score.bad_pair_mask_low << ' '
           << individual.score.bad_pair_mask_high;
    for (std::uint8_t comparator : individual.candidate) {
      output << ' ' << static_cast<unsigned>(comparator);
    }
    output << '\n';
  }
  atomic_write(path, output.str());
}

std::uint64_t load_checkpoint(const std::filesystem::path& path,
                              std::mt19937_64& random,
                              std::vector<Individual>& population,
                              bool& needs_rescore,
                              bool allow_identity = false) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error("cannot open checkpoint: " + path.string());
  }
  std::string line;
  std::getline(input, line);
  const bool version_one = line == "SORTINGNETS_CHECKPOINT_V1";
  const bool version_two = line == "SORTINGNETS_CHECKPOINT_V2";
  const bool version_three = line == "SORTINGNETS_CHECKPOINT_V3";
  if (!version_one && !version_two && !version_three) {
    throw std::runtime_error("unsupported checkpoint format");
  }
  needs_rescore = !version_three;
  std::uint64_t generation = 0;
  input >> generation;
  input >> random;
  std::size_t count = 0;
  input >> count;
  population.resize(count);
  for (Individual& individual : population) {
    input >> individual.score.failing_inputs
          >> individual.score.inversion_events;
    if (version_two || version_three) {
      input >> individual.score.bad_channels
            >> individual.score.failure_hash
            >> individual.score.behavior_hash;
      if (version_three) {
        input >> individual.score.bad_pair_mask_low
              >> individual.score.bad_pair_mask_high;
      } else {
        individual.score.bad_pair_mask_low = 0;
        individual.score.bad_pair_mask_high = 0;
      }
      individual.score.reserved = 0;
    } else {
      individual.score.bad_channels = 0;
      individual.score.reserved = 0;
      individual.score.failure_hash = 0;
      individual.score.behavior_hash = 0;
      individual.score.bad_pair_mask_low = 0;
      individual.score.bad_pair_mask_high = 0;
    }
    for (std::uint8_t& comparator : individual.candidate) {
      unsigned value = 0;
      input >> value;
      const unsigned alphabet_size =
          allow_identity
              ? kComparatorAlphabetSize
              : kComparatorCount;
      if (value >= alphabet_size) {
        throw std::runtime_error("invalid comparator in checkpoint");
      }
      comparator = static_cast<std::uint8_t>(value);
    }
  }
  if (!input) {
    throw std::runtime_error("truncated checkpoint");
  }
  std::sort(population.begin(), population.end(), individual_less);
  return generation;
}

std::vector<Individual> merge_population(
    const std::vector<Individual>& old_population,
    const std::vector<Candidate>& candidates,
    const std::vector<Score>& scores, std::size_t target_size,
    std::mt19937_64& random, double elite_fraction) {
  std::vector<Individual> combined;
  combined.reserve(old_population.size() + candidates.size());
  combined.insert(combined.end(), old_population.begin(),
                  old_population.end());
  for (std::size_t index = 0; index < candidates.size(); ++index) {
    combined.push_back({candidates[index], scores[index]});
  }
  std::sort(combined.begin(), combined.end(), individual_less);

  std::vector<Individual> genotype_unique;
  genotype_unique.reserve(combined.size());
  std::unordered_set<Candidate, CandidateHash> seen_genotypes;
  seen_genotypes.reserve(combined.size());
  for (Individual& individual : combined) {
    if (seen_genotypes.insert(individual.candidate).second) {
      genotype_unique.push_back(std::move(individual));
    }
  }

  std::vector<Individual> pool;
  pool.reserve(genotype_unique.size());
  std::unordered_map<std::uint64_t, std::uint8_t> behavior_counts;
  behavior_counts.reserve(genotype_unique.size());
  for (const Individual& individual : genotype_unique) {
    std::uint8_t& count =
        behavior_counts[individual.score.behavior_hash];
    if (count < 2) {
      pool.push_back(individual);
      ++count;
    }
  }

  // If the capped behavior pool is smaller than requested, fill the remainder
  // with distinct genotypes. Normally the behavior pool is much larger; this
  // fallback also makes hash collision harmless.
  if (pool.size() < target_size) {
    std::unordered_set<Candidate, CandidateHash> already_selected;
    already_selected.reserve(target_size);
    for (const Individual& individual : pool) {
      already_selected.insert(individual.candidate);
    }
    for (const Individual& individual : genotype_unique) {
      if (pool.size() == target_size) {
        break;
      }
      if (already_selected.insert(individual.candidate).second) {
        pool.push_back(individual);
      }
    }
    std::sort(pool.begin(), pool.end(), individual_less);
  }
  if (pool.size() <= target_size) {
    return pool;
  }

  const std::size_t elite_count = std::max<std::size_t>(
      1, static_cast<std::size_t>(target_size * elite_fraction));
  std::vector<Individual> result;
  result.reserve(target_size);
  result.insert(result.end(), pool.begin(), pool.begin() + elite_count);

  // Keep best representatives of distinct failure sets in half of the
  // non-elite slots. Near the record boundary many different output
  // behaviors can have exactly the same few counterexamples; selecting only
  // by score otherwise collapses the population onto one defect basin.
  std::vector<bool> selected(pool.size(), false);
  std::unordered_set<std::uint64_t> seen_failure_sets;
  seen_failure_sets.reserve(target_size);
  for (std::size_t index = 0; index < elite_count; ++index) {
    selected[index] = true;
    seen_failure_sets.insert(pool[index].score.failure_hash);
  }
  const std::size_t novelty_limit =
      elite_count + (target_size - elite_count) / 2;
  for (std::size_t index = elite_count;
       index < pool.size() && result.size() < novelty_limit; ++index) {
    if (seen_failure_sets.insert(pool[index].score.failure_hash).second) {
      selected[index] = true;
      result.push_back(pool[index]);
    }
  }

  // Fill the remainder randomly from distinct semantic behaviors instead of
  // collapsing onto one sequence-equivalence neighborhood.
  std::vector<std::size_t> tail_indices;
  tail_indices.reserve(pool.size() - result.size());
  for (std::size_t index = elite_count; index < pool.size(); ++index) {
    if (!selected[index]) {
      tail_indices.push_back(index);
    }
  }
  std::shuffle(tail_indices.begin(), tail_indices.end(), random);
  for (std::size_t index : tail_indices) {
    if (result.size() == target_size) {
      break;
    }
    result.push_back(std::move(pool[index]));
  }
  std::sort(result.begin(), result.end(), individual_less);
  return result;
}

std::size_t pick_parent(const std::vector<Individual>& population,
                        std::mt19937_64& random) {
  std::uniform_int_distribution<std::size_t> distribution(
      0, population.size() - 1);
  std::size_t winner = distribution(random);
  for (int round = 0; round < 3; ++round) {
    winner = std::min(winner, distribution(random));
  }
  return winner;
}

bool shares_wire(std::uint8_t first, std::uint8_t second) {
  return g_left[first] == g_left[second] ||
         g_left[first] == g_right[second] ||
         g_right[first] == g_left[second] ||
         g_right[first] == g_right[second];
}

class PositionModel {
 public:
  explicit PositionModel(const std::vector<Individual>& population) {
    std::array<std::array<std::uint32_t, kComparatorCount>,
               kNetworkLength>
        weights{};
    for (auto& position : weights) {
      position.fill(1);  // Keep support over every possible comparator.
    }

    const std::size_t learned_count =
        std::min<std::size_t>(2048, population.size());
    for (std::size_t rank = 0; rank < learned_count; ++rank) {
      const std::uint32_t rank_weight =
          1 + static_cast<std::uint32_t>(
                  (learned_count - rank) * 31 / learned_count);
      for (int position = 0; position < kNetworkLength; ++position) {
        weights[position][population[rank].candidate[position]] +=
            rank_weight;
      }
    }

    for (int position = 0; position < kNetworkLength; ++position) {
      std::uint32_t total = 0;
      for (int comparator = 0; comparator < kComparatorCount;
           ++comparator) {
        total += weights[position][comparator];
        cumulative_[position][comparator] = total;
      }
      totals_[position] = total;
    }
  }

  std::uint8_t sample(int position, std::mt19937_64& random) const {
    std::uniform_int_distribution<std::uint32_t> distribution(
        1, totals_[position]);
    const std::uint32_t draw = distribution(random);
    const auto& cumulative = cumulative_[position];
    const auto found =
        std::lower_bound(cumulative.begin(), cumulative.end(), draw);
    return static_cast<std::uint8_t>(
        std::distance(cumulative.begin(), found));
  }

 private:
  std::array<std::array<std::uint32_t, kComparatorCount>,
             kNetworkLength>
      cumulative_{};
  std::array<std::uint32_t, kNetworkLength> totals_{};
};

void mutate_once(Candidate& candidate, const Candidate& second_parent,
                 const PositionModel& position_model,
                 std::mt19937_64& random) {
  std::uniform_int_distribution<int> position_distribution(
      0, kNetworkLength - 1);
  std::uniform_int_distribution<int> comparator_distribution(
      0, kComparatorCount - 1);
  std::uniform_int_distribution<int> wire_distribution(0, kInputs - 1);
  std::uniform_int_distribution<int> operation_distribution(0, 7);
  const int operation = operation_distribution(random);

  if (operation == 0) {
    const int position = position_distribution(random);
    int replacement =
        (random() % 10 < 7)
            ? position_model.sample(position, random)
            : comparator_distribution(random);
    while (replacement == candidate[position]) {
      replacement = comparator_distribution(random);
    }
    candidate[position] = static_cast<std::uint8_t>(replacement);
  } else if (operation == 1) {
    const int position = position_distribution(random);
    const int old = candidate[position];
    const int retained =
        (random() & 1) ? g_left[old] : g_right[old];
    int other = wire_distribution(random);
    while (other == retained) {
      other = wire_distribution(random);
    }
    candidate[position] =
        static_cast<std::uint8_t>(g_pair_to_id[retained][other]);
  } else if (operation == 2) {
    int first = position_distribution(random);
    int second = position_distribution(random);
    for (int attempt = 0;
         attempt < 12 && !shares_wire(candidate[first], candidate[second]);
         ++attempt) {
      second = position_distribution(random);
    }
    if (first != second) {
      std::swap(candidate[first], candidate[second]);
    }
  } else if (operation == 3) {
    int first = position_distribution(random);
    int second = position_distribution(random);
    if (first < second) {
      std::rotate(candidate.begin() + first,
                  candidate.begin() + first + 1,
                  candidate.begin() + second + 1);
    } else if (second < first) {
      std::rotate(candidate.begin() + second,
                  candidate.begin() + first,
                  candidate.begin() + first + 1);
    }
  } else if (operation == 4) {
    const int first = position_distribution(random);
    const int second = position_distribution(random);
    const int first_id = candidate[first];
    const int second_id = candidate[second];
    const int a = g_left[first_id];
    const int b = g_right[first_id];
    const int c = g_left[second_id];
    const int d = g_right[second_id];
    if (first != second && a != c && a != d && b != c && b != d) {
      if (random() & 1) {
        candidate[first] =
            static_cast<std::uint8_t>(g_pair_to_id[a][c]);
        candidate[second] =
            static_cast<std::uint8_t>(g_pair_to_id[b][d]);
      } else {
        candidate[first] =
            static_cast<std::uint8_t>(g_pair_to_id[a][d]);
        candidate[second] =
            static_cast<std::uint8_t>(g_pair_to_id[b][c]);
      }
    }
  } else if (operation == 5) {
    const int first = position_distribution(random);
    for (int second = first + 1; second < kNetworkLength; ++second) {
      if (shares_wire(candidate[first], candidate[second])) {
        std::swap(candidate[first], candidate[second]);
        break;
      }
    }
  } else if (operation == 6) {
    int first = position_distribution(random);
    int second = position_distribution(random);
    if (first > second) {
      std::swap(first, second);
    }
    if (first == second) {
      second = std::min(kNetworkLength, first + 1);
    }
    std::copy(second_parent.begin() + first,
              second_parent.begin() + second, candidate.begin() + first);
  } else {
    const int source = position_distribution(random);
    const int destination = position_distribution(random);
    candidate[destination] = candidate[source];
    if (source != destination && (random() & 1)) {
      candidate[source] =
          (random() % 10 < 7)
              ? position_model.sample(source, random)
              : static_cast<std::uint8_t>(
                    comparator_distribution(random));
    }
  }
}

void apply_guided_repair(Candidate& candidate, const Score& score,
                         std::mt19937_64& random) {
  std::array<int, kComparatorCount> repairs{};
  int repair_count = 0;
  for (int comparator = 0; comparator < kComparatorCount;
       ++comparator) {
    const bool present =
        comparator < 64
            ? ((score.bad_pair_mask_low >> comparator) & 1ULL) != 0
            : ((score.bad_pair_mask_high >> (comparator - 64)) &
               1ULL) != 0;
    if (present) {
      repairs[repair_count++] = comparator;
    }
  }
  if (repair_count == 0) {
    for (int channel = 0; channel < kInputs - 1; ++channel) {
      if (score.bad_channels & (1u << channel)) {
        repairs[repair_count++] =
            g_pair_to_id[channel][channel + 1];
      }
    }
  }
  if (repair_count == 0) {
    return;
  }
  std::uniform_int_distribution<int> repair_distribution(
      0, repair_count - 1);
  const std::uint8_t repair = static_cast<std::uint8_t>(
      repairs[repair_distribution(random)]);
  std::uniform_int_distribution<int> position_distribution(
      0, kNetworkLength - 1);
  const int deleted = position_distribution(random);

  int inserted = 0;
  const std::uint64_t placement = random() % 10;
  if (placement < 5) {
    inserted = kNetworkLength - 1;
  } else if (placement < 8) {
    std::uniform_int_distribution<int> tail_distribution(
        kNetworkLength * 2 / 3, kNetworkLength - 1);
    inserted = tail_distribution(random);
  } else {
    inserted = position_distribution(random);
  }

  candidate[deleted] = repair;
  if (deleted < inserted) {
    std::rotate(candidate.begin() + deleted,
                candidate.begin() + deleted + 1,
                candidate.begin() + inserted + 1);
  } else if (inserted < deleted) {
    std::rotate(candidate.begin() + inserted,
                candidate.begin() + deleted,
                candidate.begin() + deleted + 1);
  }
}

bool apply_guided_child_repair(
    Candidate& candidate, const Score& score,
    std::mt19937_64& random) {
  std::array<int, kComparatorCount> repairs{};
  int repair_count = 0;
  for (int comparator = 0; comparator < kComparatorCount;
       ++comparator) {
    const bool present =
        comparator < 64
            ? ((score.bad_pair_mask_low >> comparator) & 1ULL) != 0
            : ((score.bad_pair_mask_high >> (comparator - 64)) &
               1ULL) != 0;
    if (present) {
      repairs[repair_count++] = comparator;
    }
  }
  if (repair_count == 0) {
    for (int channel = 0; channel < kInputs - 1; ++channel) {
      if (score.bad_channels & (1u << channel)) {
        repairs[repair_count++] =
            g_pair_to_id[channel][channel + 1];
      }
    }
  }
  if (repair_count == 0) {
    return false;
  }

  std::uniform_int_distribution<int> repair_distribution(
      0, repair_count - 1);
  const std::uint8_t repair = static_cast<std::uint8_t>(
      repairs[repair_distribution(random)]);
  std::uniform_int_distribution<int> position_distribution(
      0, kNetworkLength - 1);
  int deleted = position_distribution(random);
  while (candidate[deleted] == kIdentityComparator) {
    deleted = position_distribution(random);
  }
  const int inserted = position_distribution(random);

  candidate[deleted] = repair;
  if (deleted < inserted) {
    std::rotate(candidate.begin() + deleted,
                candidate.begin() + deleted + 1,
                candidate.begin() + inserted + 1);
  } else if (inserted < deleted) {
    std::rotate(candidate.begin() + inserted,
                candidate.begin() + deleted,
                candidate.begin() + deleted + 1);
  }
  return true;
}

std::vector<Candidate> make_offspring(
    const std::vector<Individual>& population, std::size_t count,
    std::uint64_t stagnation, std::mt19937_64& random) {
  std::vector<Candidate> result;
  result.reserve(count);
  const int maximum_mutations =
      std::min<int>(12, 3 + static_cast<int>(stagnation / 100));
  std::uniform_int_distribution<int> mutation_distribution(
      1, maximum_mutations);
  std::bernoulli_distribution local_step(0.72);
  std::bernoulli_distribution guided_step(0.35);
  std::bernoulli_distribution perturb_guided(0.30);
  const PositionModel position_model(population);

  while (result.size() < count) {
    const std::size_t first = pick_parent(population, random);
    const std::size_t second = pick_parent(population, random);
    Candidate candidate = population[first].candidate;
    if ((population[first].score.bad_pair_mask_low != 0 ||
         population[first].score.bad_pair_mask_high != 0 ||
         population[first].score.bad_channels != 0) &&
        guided_step(random)) {
      apply_guided_repair(candidate, population[first].score, random);
      if (perturb_guided(random)) {
        mutate_once(candidate, population[second].candidate,
                    position_model, random);
      }
    } else {
      int mutations =
          local_step(random) ? 1 : mutation_distribution(random);
      for (int mutation = 0; mutation < mutations; ++mutation) {
        mutate_once(candidate, population[second].candidate,
                    position_model, random);
      }
    }
    result.push_back(candidate);
  }
  return result;
}

std::vector<Candidate> make_broad_offspring(
    const std::vector<Individual>& population, std::size_t count,
    std::mt19937_64& random) {
  std::vector<Candidate> result;
  result.reserve(count);
  const PositionModel position_model(population);
  std::uniform_int_distribution<std::size_t> parent_distribution(
      0, population.size() - 1);
  std::uniform_int_distribution<int> mutation_distribution(4, 24);
  std::bernoulli_distribution guided_step(0.20);

  while (result.size() < count) {
    const std::size_t first = parent_distribution(random);
    const std::size_t second = parent_distribution(random);
    Candidate candidate = population[first].candidate;
    const int mutations = mutation_distribution(random);
    for (int mutation = 0; mutation < mutations; ++mutation) {
      if (guided_step(random) &&
          (population[first].score.bad_pair_mask_low != 0 ||
           population[first].score.bad_pair_mask_high != 0)) {
        apply_guided_repair(
            candidate, population[first].score, random);
      } else {
        mutate_once(candidate, population[second].candidate,
                    position_model, random);
      }
    }
    result.push_back(candidate);
  }
  return result;
}

void scan_parent_deletions(
    GpuEvaluator& evaluator,
    const std::vector<Individual>& parents,
    std::vector<Individual>& child_frontier,
    std::unordered_map<std::uint64_t, Individual>& mask_archive,
    std::unordered_map<std::uint64_t, Individual>& promising_parents,
    const Options& options, std::mt19937_64& random,
    std::uint64_t generation, std::uint64_t& evaluated,
    double& kernel_seconds, bool& found_record) {
  std::vector<Candidate> batch;
  batch.reserve(options.batch);
  std::vector<Individual> batch_parents;
  batch_parents.reserve(options.batch);
  struct GuidedSource {
    Candidate candidate;
    Individual parent;
    Score score;
  };
  std::vector<GuidedSource> guided_sources;
  bool capture_guided_sources = true;
  std::unordered_set<Candidate, CandidateHash> unique_children;
  unique_children.reserve(parents.size() * kNetworkLength);

  auto flush = [&]() {
    if (batch.empty() || found_record || g_stop_requested) {
      return;
    }
    auto evaluated_batch = evaluator.evaluate(batch);
    kernel_seconds += evaluated_batch.second / 1000.0;
    evaluated += batch.size();
    const bool had_frontier = !child_frontier.empty();
    const Score old_best =
        had_frontier
            ? child_frontier.front().score
            : Score{std::numeric_limits<std::uint32_t>::max(),
                    std::numeric_limits<std::uint32_t>::max(),
                    0, 0, 0, 0, 0, 0};
    for (std::size_t index = 0;
         index < evaluated_batch.first.size(); ++index) {
      if (evaluated_batch.first[index].failing_inputs <=
          options.parent_archive_failures) {
        const Individual archived{
            batch[index], evaluated_batch.first[index]};
        auto found = mask_archive.find(
            archived.score.failure_hash);
        if (found == mask_archive.end() ||
            individual_less(archived, found->second)) {
          mask_archive[archived.score.failure_hash] = archived;
          promising_parents[archived.score.failure_hash] =
              batch_parents[index];
        }
        if (capture_guided_sources &&
            evaluated_batch.first[index].failing_inputs > 0) {
          guided_sources.push_back(
              {batch[index], batch_parents[index],
               evaluated_batch.first[index]});
        }
      }
      if (evaluated_batch.first[index].failing_inputs == 0) {
        const Individual record{
            batch[index], evaluated_batch.first[index]};
        write_parent_child(
            options.output, record, generation,
            "parent-walk-record", evaluated);
        std::cout << "PARENT WALK RECORD CANDIDATE FOUND after "
                  << evaluated << " evaluations\n";
        found_record = true;
        break;
      }
    }
    child_frontier = merge_population(
        child_frontier, batch, evaluated_batch.first,
        options.population, random, 0.90);
    if (!child_frontier.empty() &&
        (!had_frontier ||
         score_less(child_frontier.front().score, old_best))) {
      std::cout << "parent-walk generation=" << generation
                << " deletion best=("
                << child_frontier.front().score.failing_inputs
                << ","
                << child_frontier.front().score.inversion_events
                << ")\n";
      write_parent_child(
          options.output, child_frontier.front(), generation,
          found_record ? "parent-walk-record"
                       : "parent-walk-deletion",
          evaluated);
    }
    batch.clear();
    batch_parents.clear();
  };

  auto enqueue_child = [&](const Candidate& child,
                           const Individual& parent) {
    if (unique_children.insert(child).second) {
      batch.push_back(child);
      batch_parents.push_back(parent);
      if (batch.size() == options.batch) {
        flush();
      }
    }
  };

  for (const Individual& parent : parents) {
    for (int deleted = 0;
         deleted < kNetworkLength &&
         !found_record && !g_stop_requested;
         ++deleted) {
      Candidate child = parent.candidate;
      child[deleted] =
          static_cast<std::uint8_t>(kIdentityComparator);
      enqueue_child(child, parent);
    }

    // Sample the much larger exact contraction neighborhood: remove two
    // parent comparators and insert one arbitrary comparator at any target
    // position.  The trailing identity keeps the GPU representation fixed at
    // parent length while the semantics contain exactly L-1 comparators.
    for (std::size_t sample = 0;
         sample < options.parent_contract_samples &&
         !found_record && !g_stop_requested;
         ++sample) {
      int first = static_cast<int>(random() % kNetworkLength);
      int second = static_cast<int>(random() % kNetworkLength);
      while (second == first) {
        second = static_cast<int>(random() % kNetworkLength);
      }
      if (first > second) {
        std::swap(first, second);
      }
      const int inserted =
          static_cast<int>(random() % (kNetworkLength - 1));
      const std::uint8_t repair = static_cast<std::uint8_t>(
          random() % kComparatorCount);

      Candidate child{};
      int source = 0;
      for (int target = 0;
           target < kNetworkLength - 1; ++target) {
        if (target == inserted) {
          child[target] = repair;
          continue;
        }
        while (source == first || source == second) {
          ++source;
        }
        child[target] = parent.candidate[source++];
      }
      child[kNetworkLength - 1] =
          static_cast<std::uint8_t>(kIdentityComparator);
      enqueue_child(child, parent);
    }
  }
  flush();

  capture_guided_sources = false;
  for (const GuidedSource& source : guided_sources) {
    for (std::size_t sample = 0;
         sample < options.parent_guided_samples &&
         !found_record && !g_stop_requested;
         ++sample) {
      Candidate repaired = source.candidate;
      if (apply_guided_child_repair(
              repaired, source.score, random)) {
        enqueue_child(repaired, source.parent);
      }
    }
  }
  flush();
}

std::vector<Individual> sorted_mask_archive(
    const std::unordered_map<std::uint64_t, Individual>& archive) {
  std::vector<Individual> result;
  result.reserve(archive.size());
  for (const auto& entry : archive) {
    result.push_back(entry.second);
  }
  std::sort(result.begin(), result.end(), individual_less);
  return result;
}

std::vector<Individual> retain_promising_parents(
    const std::vector<Individual>& population,
    const std::unordered_map<std::uint64_t, Individual>& promising,
    std::size_t population_size) {
  std::vector<std::pair<std::uint64_t, Individual>> ordered(
      promising.begin(), promising.end());
  std::sort(
      ordered.begin(), ordered.end(),
      [](const auto& left, const auto& right) {
        if (left.first != right.first) {
          return left.first < right.first;
        }
        return left.second.candidate < right.second.candidate;
      });

  std::vector<Individual> result;
  result.reserve(population_size);
  std::unordered_set<Candidate, CandidateHash> seen;
  seen.reserve(population_size * 2);
  for (const auto& entry : ordered) {
    if (result.size() == population_size) {
      break;
    }
    if (seen.insert(entry.second.candidate).second) {
      result.push_back(entry.second);
    }
  }
  for (const Individual& individual : population) {
    if (result.size() == population_size) {
      break;
    }
    if (seen.insert(individual.candidate).second) {
      result.push_back(individual);
    }
  }
  return result;
}

std::vector<Individual> serialized_promising_parents(
    const std::unordered_map<std::uint64_t, Individual>& promising) {
  std::vector<Individual> result;
  result.reserve(promising.size());
  for (const auto& entry : promising) {
    Individual encoded = entry.second;
    encoded.score.failure_hash = entry.first;
    result.push_back(encoded);
  }
  std::sort(result.begin(), result.end(), individual_less);
  return result;
}

int run_parent_walk(
    GpuEvaluator& evaluator, const Options& options,
    std::mt19937_64& random,
    const std::chrono::steady_clock::time_point& started) {
  std::vector<Individual> population;
  std::uint64_t generation = 0;
  std::uint64_t evaluated = 0;
  double kernel_seconds = 0.0;
  bool found_record = false;
  std::vector<Individual> initial_scan_parents;
  std::vector<Individual> child_frontier;
  std::unordered_map<std::uint64_t, Individual> mask_archive;
  std::unordered_map<std::uint64_t, Individual> promising_parents;

  if (!options.resume.empty()) {
    bool needs_rescore = false;
    generation = load_checkpoint(
        options.resume, random, population, needs_rescore);
    if (population.empty()) {
      throw std::runtime_error(
          "parent-walk checkpoint contains an empty population");
    }
    if (needs_rescore) {
      std::vector<Candidate> candidates;
      candidates.reserve(population.size());
      for (const Individual& individual : population) {
        candidates.push_back(individual.candidate);
      }
      auto rescored = evaluator.evaluate(candidates);
      kernel_seconds += rescored.second / 1000.0;
      evaluated += candidates.size();
      for (std::size_t index = 0;
           index < population.size(); ++index) {
        population[index].score = rescored.first[index];
      }
    }
  } else {
    std::vector<Candidate> loaded = load_target_candidates(
        options.candidates, options.candidate_index);
    std::unordered_set<Candidate, CandidateHash> unique_parents;
    unique_parents.reserve(loaded.size());
    std::vector<Candidate> candidates;
    candidates.reserve(loaded.size());
    for (const Candidate& candidate : loaded) {
      const Candidate canonical =
          canonical_mirror_candidate(candidate);
      if (unique_parents.insert(canonical).second) {
        candidates.push_back(canonical);
      }
    }
    std::cout << "parent-walk loaded " << candidates.size()
              << " mirror-canonical source networks\n";
    for (std::size_t offset = 0; offset < candidates.size();
         offset += options.batch) {
      const std::size_t end =
          std::min(candidates.size(), offset + options.batch);
      std::vector<Candidate> batch(
          candidates.begin() + offset, candidates.begin() + end);
      auto scored = evaluator.evaluate(batch);
      kernel_seconds += scored.second / 1000.0;
      evaluated += batch.size();
      for (const Score& score : scored.first) {
        if (score.failing_inputs != 0) {
          throw std::runtime_error(
              "--parent-walk input contains a non-sorting network");
        }
      }
      for (std::size_t index = 0; index < batch.size(); ++index) {
        initial_scan_parents.push_back(
            {batch[index], scored.first[index]});
      }
      population = merge_population(
          population, batch, scored.first,
          options.population, random, 0.75);
    }
  }

  if (!options.resume.empty()) {
    const auto load_identity_frontier =
        [&](const std::filesystem::path& path,
            std::vector<Individual>& destination) {
          if (!std::filesystem::exists(path)) {
            return;
          }
          std::mt19937_64 saved_random = random;
          bool needs_rescore = false;
          load_checkpoint(
              path, saved_random, destination,
              needs_rescore, true);
          if (needs_rescore) {
            std::vector<Candidate> candidates;
            candidates.reserve(destination.size());
            for (const Individual& individual : destination) {
              candidates.push_back(individual.candidate);
            }
            auto rescored = evaluator.evaluate(candidates);
            kernel_seconds += rescored.second / 1000.0;
            evaluated += candidates.size();
            for (std::size_t index = 0;
                 index < destination.size(); ++index) {
              destination[index].score = rescored.first[index];
            }
            std::sort(
                destination.begin(), destination.end(),
                individual_less);
          }
        };
    load_identity_frontier(
        options.output / "deletion_checkpoint.txt",
        child_frontier);
    std::vector<Individual> archived_masks;
    load_identity_frontier(
        options.output / "mask_archive_checkpoint.txt",
        archived_masks);
    for (const Individual& individual : archived_masks) {
      mask_archive[individual.score.failure_hash] = individual;
    }
    std::vector<Individual> archived_promising;
    load_identity_frontier(
        options.output / "promising_parent_checkpoint.txt",
        archived_promising);
    for (Individual individual : archived_promising) {
      const std::uint64_t failure_hash =
          individual.score.failure_hash;
      individual.score.failure_hash = 0;
      promising_parents[failure_hash] = individual;
    }
    std::cout << "parent-walk restored deletion_frontier="
              << child_frontier.size()
              << " archived_masks=" << mask_archive.size()
              << " promising_parents="
              << promising_parents.size()
              << "\n";
  }

  for (const Individual& parent : population) {
    if (parent.score.failing_inputs != 0) {
      throw std::runtime_error(
          "parent-walk population contains a non-sorting network");
    }
  }
  std::sort(population.begin(), population.end(), individual_less);

  std::unordered_set<Candidate, CandidateHash> seen_parents;
  seen_parents.reserve(options.population * 8);
  for (const Individual& parent : initial_scan_parents) {
    seen_parents.insert(parent.candidate);
  }
  for (Individual& parent : population) {
    parent.candidate =
        canonical_mirror_candidate(parent.candidate);
    seen_parents.insert(parent.candidate);
  }
  std::sort(population.begin(), population.end(), individual_less);
  population.erase(
      std::unique(
          population.begin(), population.end(),
          [](const Individual& left, const Individual& right) {
            return left.candidate == right.candidate;
          }),
      population.end());

  const std::vector<Individual>& parents_to_scan =
      initial_scan_parents.empty()
          ? population
          : initial_scan_parents;
  scan_parent_deletions(
      evaluator, parents_to_scan, child_frontier, mask_archive,
      promising_parents,
      options, random,
      generation, evaluated, kernel_seconds, found_record);
  if (child_frontier.empty()) {
    throw std::runtime_error(
        "parent-walk deletion scan produced an empty frontier");
  }
  if (found_record) {
    return 10;
  }
  population = retain_promising_parents(
      population, promising_parents, options.population);

  std::uint64_t accepted_total = 0;
  std::uint64_t stagnation = 0;
  while (!found_record && !g_stop_requested &&
         (options.generations == 0 ||
          generation < options.generations)) {
    ++generation;
    std::vector<Candidate> offspring;
    const bool broad_generation =
        options.parent_broad_every != 0 &&
        generation % options.parent_broad_every == 0;
    if (broad_generation) {
      offspring = make_broad_offspring(
          population, options.batch, random);
    } else if (promising_parents.empty()) {
      offspring = make_offspring(
          population, options.batch, stagnation, random);
    } else {
      const std::size_t focused_size =
          std::min<std::size_t>(2048, population.size());
      std::vector<Individual> focused_population =
          retain_promising_parents(
              population, promising_parents, focused_size);
      const std::size_t focused_offspring = options.batch / 2;
      offspring = make_offspring(
          focused_population, focused_offspring,
          stagnation, random);
      std::vector<Candidate> exploratory = make_offspring(
          population, options.batch - focused_offspring,
          stagnation, random);
      offspring.insert(
          offspring.end(), exploratory.begin(), exploratory.end());
    }
    auto scored = evaluator.evaluate(offspring);
    kernel_seconds += scored.second / 1000.0;
    evaluated += offspring.size();

    std::vector<Candidate> new_candidates;
    std::vector<Score> new_scores;
    new_candidates.reserve(offspring.size() / 100 + 1);
    new_scores.reserve(offspring.size() / 100 + 1);
    for (std::size_t index = 0; index < offspring.size(); ++index) {
      if (scored.first[index].failing_inputs != 0) {
        continue;
      }
      Candidate canonical =
          canonical_mirror_candidate(offspring[index]);
      if (seen_parents.insert(canonical).second) {
        new_candidates.push_back(canonical);
        new_scores.push_back(scored.first[index]);
      }
    }

    std::vector<Individual> new_parents;
    new_parents.reserve(new_candidates.size());
    for (std::size_t index = 0;
         index < new_candidates.size(); ++index) {
      new_parents.push_back(
          {new_candidates[index], new_scores[index]});
    }
    if (new_parents.empty()) {
      ++stagnation;
    } else {
      accepted_total += new_parents.size();
      stagnation = 0;
      population = merge_population(
          population, new_candidates, new_scores,
          options.population, random, 0.50);
      scan_parent_deletions(
          evaluator, new_parents, child_frontier, mask_archive,
          promising_parents,
          options, random,
          generation, evaluated, kernel_seconds, found_record);
      population = retain_promising_parents(
          population, promising_parents, options.population);
    }
    if (broad_generation) {
      std::cout << "parent-walk broad generation=" << generation
                << " new_valid=" << new_parents.size() << "\n";
    }

    if (generation % options.checkpoint_every == 0 ||
        found_record) {
      const double elapsed =
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() - started)
              .count();
      save_checkpoint(
          options.output / "checkpoint.txt", generation,
          random, population);
      save_checkpoint(
          options.output / "deletion_checkpoint.txt",
          generation, random, child_frontier);
      save_checkpoint(
          options.output / "mask_archive_checkpoint.txt",
          generation, random, sorted_mask_archive(mask_archive));
      save_checkpoint(
          options.output / "promising_parent_checkpoint.txt",
          generation, random,
          serialized_promising_parents(promising_parents));
      write_status(
          options.output, child_frontier.front(), generation,
          found_record ? "parent-walk-record" : "parent-walk",
          evaluated, elapsed, kernel_seconds);
      std::cout << "parent-walk checkpoint generation="
                << generation
                << " parents=" << population.size()
                << " new_valid=" << new_parents.size()
                << " accepted_total=" << accepted_total
                << " archived_masks=" << mask_archive.size()
                << " promising_parents="
                << promising_parents.size()
                << " deletion_best=("
                << child_frontier.front().score.failing_inputs
                << ","
                << child_frontier.front().score.inversion_events
                << ") rate=" << std::fixed
                << std::setprecision(0)
                << (elapsed > 0.0 ? evaluated / elapsed : 0.0)
                << " candidates/s\n";
    }
  }

  const double elapsed =
      std::chrono::duration<double>(
          std::chrono::steady_clock::now() - started)
          .count();
  save_checkpoint(
      options.output / "checkpoint.txt", generation,
      random, population);
  save_checkpoint(
      options.output / "deletion_checkpoint.txt", generation,
      random, child_frontier);
  save_checkpoint(
      options.output / "mask_archive_checkpoint.txt", generation,
      random, sorted_mask_archive(mask_archive));
  save_checkpoint(
      options.output / "promising_parent_checkpoint.txt",
      generation, random,
      serialized_promising_parents(promising_parents));
  write_status(
      options.output, child_frontier.front(), generation,
      found_record ? "parent-walk-record" : "parent-walk-stopped",
      evaluated, elapsed, kernel_seconds);
  write_parent_child(
      options.output, child_frontier.front(), generation,
      found_record ? "parent-walk-record" : "parent-walk-stopped",
      evaluated);
  return found_record ? 10 : 0;
}

std::vector<Individual> score_and_merge(
    GpuEvaluator& evaluator, std::vector<Individual> population,
    const std::vector<Candidate>& candidates, const Options& options,
    std::mt19937_64& random, std::uint64_t& evaluated,
    double& kernel_seconds, bool& found_record, double elite_fraction) {
  auto evaluated_batch = evaluator.evaluate(candidates);
  const std::vector<Score>& scores = evaluated_batch.first;
  kernel_seconds += evaluated_batch.second / 1000.0;
  evaluated += candidates.size();

  for (std::size_t index = 0; index < scores.size(); ++index) {
    if (scores[index].failing_inputs == 0) {
      const Individual record{candidates[index], scores[index]};
      write_best(options.output, record, 0, "record-found", evaluated);
      std::cout << "RECORD CANDIDATE FOUND after " << evaluated
                << " evaluations\n";
      found_record = true;
      break;
    }
  }
  return merge_population(population, candidates, scores,
                          options.population, random, elite_fraction);
}

std::vector<Individual> search_contiguous_contractions(
    GpuEvaluator& evaluator, const std::vector<SeedNetwork>& seeds,
    const Options& options, std::mt19937_64& random,
    std::uint64_t& evaluated, double& kernel_seconds,
    bool& found_record) {
  const int source_length = kNetworkLength + 1;
  const int block_length = options.contraction_block;
  const int replacement_length = block_length - 1;
  const int window_count = source_length - block_length + 1;
  const int start_begin =
      options.contraction_start >= 0 ? options.contraction_start : 0;
  const int start_end =
      options.contraction_stop >= 0
          ? options.contraction_stop
          : window_count;
  std::uint64_t replacements_per_window = 1;
  for (int position = 0; position < replacement_length; ++position) {
    if (replacements_per_window >
        std::numeric_limits<std::uint64_t>::max() /
            kComparatorCount) {
      throw std::runtime_error(
          "contraction neighborhood exceeds 64-bit indexing");
    }
    replacements_per_window *= kComparatorCount;
  }

  std::vector<Individual> population;
  std::vector<Candidate> batch;
  batch.reserve(options.batch);
  std::uint64_t local_evaluated = 0;
  std::uint64_t next_progress = 10000000;

  auto flush = [&]() {
    if (batch.empty() || found_record || g_stop_requested) {
      return;
    }
    const Score old_best =
        population.empty()
            ? Score{std::numeric_limits<std::uint32_t>::max(),
                    std::numeric_limits<std::uint32_t>::max(),
                    0, 0, 0, 0, 0, 0}
            : population.front().score;
    const std::size_t batch_size = batch.size();
    population = score_and_merge(
        evaluator, std::move(population), batch, options, random,
        evaluated, kernel_seconds, found_record, 0.995);
    local_evaluated += batch_size;
    batch.clear();
    if (!population.empty() &&
        score_less(population.front().score, old_best)) {
      write_best(options.output, population.front(), 0,
                 "contiguous-contraction", evaluated);
    }
    if (local_evaluated >= next_progress) {
      std::cout << "contraction evaluated=" << local_evaluated
                << " best=("
                << population.front().score.failing_inputs << ","
                << population.front().score.inversion_events << ")\n";
      next_progress += 10000000;
    }
  };

  for (const SeedNetwork& seed : seeds) {
    for (int start = start_begin;
         start < start_end &&
         !found_record && !g_stop_requested;
         ++start) {
      for (std::uint64_t code = 0;
           code < replacements_per_window &&
           !found_record && !g_stop_requested;
           ++code) {
        Candidate candidate{};
        for (int position = 0; position < start; ++position) {
          candidate[position] = seed[position];
        }
        std::uint64_t digits = code;
        for (int offset = 0; offset < replacement_length; ++offset) {
          candidate[start + offset] = static_cast<std::uint8_t>(
              digits % kComparatorCount);
          digits /= kComparatorCount;
        }
        for (int source = start + block_length;
             source < source_length; ++source) {
          candidate[source - 1] = seed[source];
        }
        batch.push_back(candidate);
        if (batch.size() == options.batch) {
          flush();
        }
      }
    }
  }
  flush();

  std::cout << "contiguous contraction "
            << (g_stop_requested ? "interrupted" : "complete")
            << " sources=" << seeds.size()
            << " block=" << block_length << "->"
            << replacement_length
            << " evaluated=" << local_evaluated;
  if (!population.empty()) {
    std::cout << " best=(" << population.front().score.failing_inputs
              << "," << population.front().score.inversion_events
              << ")";
  }
  std::cout << "\n";
  return population;
}

std::vector<Individual> intensify_best_candidate(
    GpuEvaluator& evaluator, std::vector<Individual> population,
    const Individual& center_individual,
    const Options& options, std::mt19937_64& random,
    std::uint64_t generation, std::uint64_t& evaluated,
    double& kernel_seconds, bool& found_record) {
  // Exhaust the most useful fixed-length edit neighborhoods around a nearly
  // working network. Two full comparator replacements comprise only
  // C(50,2)*90^2 = 9,922,500 candidates, small enough to enumerate on an A100.
  const Candidate center = center_individual.candidate;
  const Score center_score = center_individual.score;
  const Score global_starting_score = population.front().score;
  std::vector<int> positions = options.radius2_positions;
  if (positions.empty()) {
    positions.reserve(kNetworkLength);
    for (int position = 0; position < kNetworkLength; ++position) {
      positions.push_back(position);
    }
  }
  std::vector<Candidate> batch;
  batch.reserve(options.batch);
  std::uint64_t local_evaluated = 0;

  auto flush = [&]() {
    if (batch.empty() || found_record || g_stop_requested) {
      return;
    }
    population = score_and_merge(
        evaluator, std::move(population), batch, options, random,
        evaluated, kernel_seconds, found_record, 0.98);
    local_evaluated += batch.size();
    batch.clear();
  };

  // Order-only and relocation neighborhoods are cheap and not expressible as
  // comparator replacements.
  for (std::size_t first_index = 0;
       first_index + 1 < positions.size(); ++first_index) {
    const int first = positions[first_index];
    for (std::size_t second_index = first_index + 1;
         second_index < positions.size(); ++second_index) {
      const int second = positions[second_index];
      Candidate swapped = center;
      std::swap(swapped[first], swapped[second]);
      batch.push_back(swapped);

      Candidate moved_right = center;
      std::rotate(moved_right.begin() + first,
                  moved_right.begin() + first + 1,
                  moved_right.begin() + second + 1);
      batch.push_back(moved_right);

      Candidate moved_left = center;
      std::rotate(moved_left.begin() + first,
                  moved_left.begin() + second,
                  moved_left.begin() + second + 1);
      batch.push_back(moved_left);
    }
  }

  // Exhaust every delete/insert repair. This changes both comparator identity
  // and ordering and is therefore not covered by position replacements.
  for (int repair = 0; repair < kComparatorCount; ++repair) {
    for (int deleted : positions) {
      for (int inserted : positions) {
        Candidate candidate = center;
        candidate[deleted] = static_cast<std::uint8_t>(repair);
        if (deleted < inserted) {
          std::rotate(candidate.begin() + deleted,
                      candidate.begin() + deleted + 1,
                      candidate.begin() + inserted + 1);
        } else if (inserted < deleted) {
          std::rotate(candidate.begin() + inserted,
                      candidate.begin() + deleted,
                      candidate.begin() + deleted + 1);
        }
        batch.push_back(candidate);
        if (batch.size() == options.batch) {
          flush();
        }
      }
    }
  }

  // Exhaustive two-position replacement.
  for (std::size_t first_index = 0;
       first_index + 1 < positions.size() &&
       !found_record && !g_stop_requested;
       ++first_index) {
    const int first = positions[first_index];
    for (std::size_t second_index = first_index + 1;
         second_index < positions.size() &&
         !found_record && !g_stop_requested;
         ++second_index) {
      const int second = positions[second_index];
      for (int first_replacement = 0;
           first_replacement < kComparatorCount; ++first_replacement) {
        if (first_replacement == center[first]) {
          continue;
        }
        for (int second_replacement = 0;
             second_replacement < kComparatorCount; ++second_replacement) {
          if (second_replacement == center[second]) {
            continue;
          }
          Candidate candidate = center;
          candidate[first] =
              static_cast<std::uint8_t>(first_replacement);
          candidate[second] =
              static_cast<std::uint8_t>(second_replacement);
          batch.push_back(candidate);
          if (batch.size() == options.batch) {
            flush();
          }
        }
      }
    }
  }
  flush();

  std::cout << "intensification generation=" << generation
            << " positions=" << positions.size()
            << " evaluated=" << local_evaluated << " start=("
            << center_score.failing_inputs << ","
            << center_score.inversion_events << ") best=("
            << population.front().score.failing_inputs << ","
            << population.front().score.inversion_events << ")\n";
  if (score_less(population.front().score, global_starting_score)) {
    write_best(options.output, population.front(), generation,
               "radius2-intensification", evaluated);
  }
  return population;
}

std::vector<Individual> intensify_radius3_window(
    GpuEvaluator& evaluator, std::vector<Individual> population,
    const Individual& center_individual, const Options& options,
    std::mt19937_64& random, std::uint64_t generation,
    std::uint64_t& evaluated, double& kernel_seconds,
    bool& found_record) {
  const Candidate center = center_individual.candidate;
  const Score center_score = center_individual.score;
  const Score global_starting_score = population.front().score;
  std::vector<Candidate> batch;
  batch.reserve(options.batch);
  std::uint64_t local_evaluated = 0;
  std::uint64_t next_progress = 10000000;
  std::vector<int> positions = options.radius3_positions;
  std::vector<Radius3ActionPool> action_pools;
  if (!options.radius3_action_pools.empty()) {
    action_pools =
        load_radius3_action_pools(options.radius3_action_pools);
    positions.reserve(action_pools.size());
    for (const Radius3ActionPool& pool : action_pools) {
      positions.push_back(pool.first);
    }
  } else if (positions.empty()) {
    for (int position = options.radius3_start;
         position < options.radius3_stop; ++position) {
      positions.push_back(position);
    }
  }
  std::vector<int> all_actions(kComparatorCount);
  for (int action = 0; action < kComparatorCount; ++action) {
    all_actions[action] = action;
  }

  auto flush = [&]() {
    if (batch.empty() || found_record || g_stop_requested) {
      return;
    }
    const std::size_t batch_size = batch.size();
    population = score_and_merge(
        evaluator, std::move(population), batch, options, random,
        evaluated, kernel_seconds, found_record, 0.995);
    local_evaluated += batch_size;
    batch.clear();
    if (local_evaluated >= next_progress) {
      std::cout << "radius3-window generation=" << generation
                << " evaluated=" << local_evaluated << " best=("
                << population.front().score.failing_inputs << ","
                << population.front().score.inversion_events << ")\n";
      next_progress += 10000000;
    }
  };

  for (std::size_t first_index = 0;
       first_index + 2 < positions.size() &&
       !found_record && !g_stop_requested;
       ++first_index) {
    const int first = positions[first_index];
    for (std::size_t second_index = first_index + 1;
         second_index + 1 < positions.size() &&
         !found_record && !g_stop_requested;
         ++second_index) {
      const int second = positions[second_index];
      for (std::size_t third_index = second_index + 1;
           third_index < positions.size() &&
           !found_record && !g_stop_requested;
           ++third_index) {
        const int third = positions[third_index];
        const std::vector<int>& first_actions =
            action_pools.empty()
                ? all_actions
                : action_pools[first_index].second;
        const std::vector<int>& second_actions =
            action_pools.empty()
                ? all_actions
                : action_pools[second_index].second;
        const std::vector<int>& third_actions =
            action_pools.empty()
                ? all_actions
                : action_pools[third_index].second;
        for (const int first_replacement : first_actions) {
          if (first_replacement == center[first]) {
            continue;
          }
          for (const int second_replacement : second_actions) {
            if (second_replacement == center[second]) {
              continue;
            }
            for (const int third_replacement : third_actions) {
              if (third_replacement == center[third]) {
                continue;
              }
              Candidate candidate = center;
              candidate[first] =
                  static_cast<std::uint8_t>(first_replacement);
              candidate[second] =
                  static_cast<std::uint8_t>(second_replacement);
              candidate[third] =
                  static_cast<std::uint8_t>(third_replacement);
              batch.push_back(candidate);
              if (batch.size() == options.batch) {
                flush();
              }
            }
          }
        }
      }
    }
  }
  flush();

  std::cout << "radius3-window "
            << (g_stop_requested ? "interrupted" : "complete")
            << " generation=" << generation << " positions=[";
  for (std::size_t index = 0; index < positions.size(); ++index) {
    std::cout << (index == 0 ? "" : ",") << positions[index];
  }
  std::cout << "] evaluated=" << local_evaluated << " start=("
            << center_score.failing_inputs << ","
            << center_score.inversion_events << ") best=("
            << population.front().score.failing_inputs << ","
            << population.front().score.inversion_events << ")"
            << (action_pools.empty() ? "" : " q-guided-actions")
            << "\n";
  if (score_less(population.front().score, global_starting_score)) {
    write_best(options.output, population.front(), generation,
               "radius3-window", evaluated);
  }
  return population;
}

std::vector<Individual> intensify_radius_guided(
    GpuEvaluator& evaluator, std::vector<Individual> population,
    const Individual& center_individual, const Options& options,
    std::mt19937_64& random, std::uint64_t generation,
    std::uint64_t& evaluated, double& kernel_seconds,
    bool& found_record, const std::filesystem::path& action_pool_path,
    std::size_t radius, const std::string& phase) {
  const Candidate center = center_individual.candidate;
  const Score center_score = center_individual.score;
  const Score global_starting_score = population.front().score;
  const std::vector<Radius3ActionPool> action_pools =
      load_radius3_action_pools(action_pool_path);
  if (action_pools.size() < radius) {
    throw std::runtime_error(
        phase + " requires at least radius action pools");
  }
  std::vector<Candidate> batch;
  batch.reserve(options.batch);
  std::uint64_t local_evaluated = 0;
  std::uint64_t next_progress = 10000000;

  auto flush = [&]() {
    if (batch.empty() || found_record || g_stop_requested) {
      return;
    }
    const std::size_t batch_size = batch.size();
    population = score_and_merge(
        evaluator, std::move(population), batch, options, random,
        evaluated, kernel_seconds, found_record, 0.995);
    local_evaluated += batch_size;
    batch.clear();
    if (local_evaluated >= next_progress) {
      std::cout << phase << " generation=" << generation
                << " evaluated=" << local_evaluated << " best=("
                << population.front().score.failing_inputs << ","
                << population.front().score.inversion_events << ")\n";
      next_progress += 10000000;
    }
  };

  Candidate candidate = center;
  std::function<void(std::size_t, std::size_t)> enumerate =
      [&](std::size_t depth, std::size_t start_index) {
        if (found_record || g_stop_requested) {
          return;
        }
        if (depth == radius) {
          batch.push_back(candidate);
          if (batch.size() == options.batch) {
            flush();
          }
          return;
        }
        const std::size_t remaining = radius - depth;
        for (std::size_t pool_index = start_index;
             pool_index + remaining <= action_pools.size();
             ++pool_index) {
          const int position = action_pools[pool_index].first;
          for (const int replacement :
               action_pools[pool_index].second) {
            if (replacement == center[position]) {
              continue;
            }
            candidate[position] =
                static_cast<std::uint8_t>(replacement);
            enumerate(depth + 1, pool_index + 1);
            if (found_record || g_stop_requested) {
              break;
            }
          }
          candidate[position] = center[position];
          if (found_record || g_stop_requested) {
            break;
          }
        }
      };
  enumerate(0, 0);
  flush();

  std::cout << phase << " "
            << (g_stop_requested ? "interrupted" : "complete")
            << " generation=" << generation
            << " positions=" << action_pools.size()
            << " evaluated=" << local_evaluated << " start=("
            << center_score.failing_inputs << ","
            << center_score.inversion_events << ") best=("
            << population.front().score.failing_inputs << ","
            << population.front().score.inversion_events << ")\n";
  if (score_less(population.front().score, global_starting_score)) {
    write_best(options.output, population.front(), generation,
               phase, evaluated);
  }
  return population;
}

void signal_handler(int) { g_stop_requested = 1; }

std::uint64_t parse_u64(const std::string& value, const char* option) {
  std::size_t consumed = 0;
  const std::uint64_t parsed = std::stoull(value, &consumed);
  if (consumed != value.size()) {
    throw std::runtime_error(std::string("invalid value for ") + option);
  }
  return parsed;
}

std::vector<int> parse_positions(
    const std::string& value, const char* option) {
  std::vector<int> positions;
  std::istringstream input(value);
  std::string field;
  while (std::getline(input, field, ',')) {
    if (field.empty()) {
      throw std::runtime_error(
          std::string(option) + " contains an empty field");
    }
    positions.push_back(
        static_cast<int>(parse_u64(field, option)));
  }
  std::sort(positions.begin(), positions.end());
  if (std::adjacent_find(positions.begin(), positions.end()) !=
      positions.end()) {
    throw std::runtime_error(
        std::string(option) + " contains a duplicate");
  }
  return positions;
}

std::vector<Radius3ActionPool> load_radius3_action_pools(
    const std::filesystem::path& path) {
  std::ifstream input(path);
  if (!input) {
    throw std::runtime_error(
        "cannot open radius-three action-pool file: " + path.string());
  }
  std::vector<Radius3ActionPool> pools;
  std::string line;
  while (std::getline(input, line)) {
    const std::size_t first_non_space =
        line.find_first_not_of(" \t\r\n");
    if (first_non_space == std::string::npos ||
        line[first_non_space] == '#') {
      continue;
    }
    std::istringstream fields(line);
    int position = -1;
    if (!(fields >> position)) {
      throw std::runtime_error(
          "invalid radius-three action-pool position");
    }
    std::vector<int> actions;
    int action = -1;
    while (fields >> action) {
      actions.push_back(action);
    }
    if (!fields.eof()) {
      throw std::runtime_error(
          "invalid radius-three action-pool field");
    }
    if (position < 0 || position >= kNetworkLength) {
      throw std::runtime_error(
          "radius-three action-pool position is outside the network");
    }
    if (actions.empty()) {
      throw std::runtime_error(
          "radius-three action pool must not be empty");
    }
    std::sort(actions.begin(), actions.end());
    if (std::adjacent_find(actions.begin(), actions.end()) !=
        actions.end()) {
      throw std::runtime_error(
          "radius-three action pool contains a duplicate action");
    }
    if (actions.front() < 0 || actions.back() >= kComparatorCount) {
      throw std::runtime_error(
          "radius-three action pool contains an invalid comparator id");
    }
    pools.emplace_back(position, std::move(actions));
  }
  if (pools.size() < 3) {
    throw std::runtime_error(
        "radius-three action pools require at least three positions");
  }
  std::sort(
      pools.begin(), pools.end(),
      [](const Radius3ActionPool& left,
         const Radius3ActionPool& right) {
        return left.first < right.first;
      });
  for (std::size_t index = 1; index < pools.size(); ++index) {
    if (pools[index - 1].first == pools[index].first) {
      throw std::runtime_error(
          "radius-three action pools repeat a position");
    }
  }
  return pools;
}

Options parse_options(int argc, char** argv) {
  Options options;
  for (int index = 1; index < argc; ++index) {
    const std::string argument = argv[index];
    auto next_value = [&]() -> std::string {
      if (++index >= argc) {
        throw std::runtime_error("missing value after " + argument);
      }
      return argv[index];
    };
    if (argument == "--seeds") {
      options.seeds = next_value();
    } else if (argument == "--candidates") {
      options.candidates = next_value();
    } else if (argument == "--candidate-index") {
      options.candidate_index = static_cast<int>(
          parse_u64(next_value(), "--candidate-index"));
    } else if (argument == "--output") {
      options.output = next_value();
    } else if (argument == "--resume") {
      options.resume = next_value();
    } else if (argument == "--population") {
      options.population = parse_u64(next_value(), "--population");
    } else if (argument == "--batch") {
      options.batch = parse_u64(next_value(), "--batch");
    } else if (argument == "--generations") {
      options.generations = parse_u64(next_value(), "--generations");
    } else if (argument == "--seed") {
      options.random_seed = parse_u64(next_value(), "--seed");
    } else if (argument == "--checkpoint-every") {
      options.checkpoint_every =
          parse_u64(next_value(), "--checkpoint-every");
    } else if (argument == "--intensify-centers") {
      options.intensify_centers =
          parse_u64(next_value(), "--intensify-centers");
    } else if (argument == "--intensify-max-failures") {
      options.intensify_max_failures =
          static_cast<std::uint32_t>(
              parse_u64(next_value(), "--intensify-max-failures"));
    } else if (argument == "--radius2-positions") {
      options.radius2_positions = parse_positions(
          next_value(), "--radius2-positions");
    } else if (argument == "--radius3-centers") {
      options.radius3_centers =
          parse_u64(next_value(), "--radius3-centers");
    } else if (argument == "--radius3-start") {
      options.radius3_start =
          static_cast<int>(parse_u64(next_value(), "--radius3-start"));
    } else if (argument == "--radius3-stop") {
      options.radius3_stop =
          static_cast<int>(parse_u64(next_value(), "--radius3-stop"));
    } else if (argument == "--radius3-positions") {
      options.radius3_positions = parse_positions(
          next_value(), "--radius3-positions");
    } else if (argument == "--radius3-action-pools") {
      options.radius3_action_pools = next_value();
    } else if (argument == "--radius4-centers") {
      options.radius4_centers =
          parse_u64(next_value(), "--radius4-centers");
    } else if (argument == "--radius4-action-pools") {
      options.radius4_action_pools = next_value();
    } else if (argument == "--radius5-centers") {
      options.radius5_centers =
          parse_u64(next_value(), "--radius5-centers");
    } else if (argument == "--radius5-action-pools") {
      options.radius5_action_pools = next_value();
    } else if (argument == "--radius6-centers") {
      options.radius6_centers =
          parse_u64(next_value(), "--radius6-centers");
    } else if (argument == "--radius6-action-pools") {
      options.radius6_action_pools = next_value();
    } else if (argument == "--contract-block") {
      options.contraction_block = static_cast<int>(
          parse_u64(next_value(), "--contract-block"));
    } else if (argument == "--contract-start") {
      options.contraction_start = static_cast<int>(
          parse_u64(next_value(), "--contract-start"));
    } else if (argument == "--contract-stop") {
      options.contraction_stop = static_cast<int>(
          parse_u64(next_value(), "--contract-stop"));
    } else if (argument == "--objective") {
      const std::string objective = next_value();
      if (objective == "failures") {
        options.objective = Objective::kFailingInputs;
      } else if (objective == "inversions") {
        options.objective = Objective::kInversionEvents;
      } else {
        throw std::runtime_error(
            "--objective must be failures or inversions");
      }
    } else if (argument == "--skip-radius1") {
      options.exhaustive_radius1 = false;
    } else if (argument == "--genotype-centers") {
      options.genotype_centers = true;
    } else if (argument == "--parent-walk") {
      options.parent_walk = true;
    } else if (argument == "--parent-contract-samples") {
      options.parent_contract_samples = parse_u64(
          next_value(), "--parent-contract-samples");
    } else if (argument == "--parent-guided-samples") {
      options.parent_guided_samples = parse_u64(
          next_value(), "--parent-guided-samples");
    } else if (argument == "--parent-broad-every") {
      options.parent_broad_every = parse_u64(
          next_value(), "--parent-broad-every");
    } else if (argument == "--parent-archive-failures") {
      options.parent_archive_failures = static_cast<std::uint32_t>(
          parse_u64(next_value(), "--parent-archive-failures"));
    } else if (argument == "--help" || argument == "-h") {
      std::cout
          << "Usage: gpu_search (--seeds FILE | --candidates FILE) "
             "[options]\n"
          << "  --candidate-index N\n"
          << "  --output DIR\n"
          << "  --resume FILE\n"
          << "  --population N\n"
          << "  --batch N\n"
          << "  --generations N (0 means unlimited)\n"
          << "  --seed N\n"
          << "  --checkpoint-every N\n"
          << "  --intensify-centers N\n"
          << "  --intensify-max-failures N\n"
          << "  --radius2-positions P0,P1,...\n"
          << "  --radius3-centers N\n"
          << "  --radius3-start N --radius3-stop N\n"
          << "  --radius3-positions P0,P1,...\n"
          << "  --radius3-action-pools FILE\n"
          << "  --radius4-centers N --radius4-action-pools FILE\n"
          << "  --radius5-centers N --radius5-action-pools FILE\n"
          << "  --radius6-centers N --radius6-action-pools FILE\n"
          << "  --contract-block N\n"
          << "  --contract-start N --contract-stop N\n"
          << "  --objective failures|inversions\n"
          << "  --genotype-centers\n"
          << "  --parent-walk (valid L parents, test every L-1 deletion)\n"
          << "  --parent-contract-samples N\n"
          << "  --parent-guided-samples N\n"
          << "  --parent-broad-every N\n"
          << "  --parent-archive-failures N\n"
          << "  --skip-radius1\n";
      std::exit(0);
    } else {
      throw std::runtime_error("unknown option: " + argument);
    }
  }
  const int input_modes =
      !options.resume.empty() + !options.seeds.empty() +
      !options.candidates.empty();
  if (input_modes != 1) {
    throw std::runtime_error(
        "use exactly one of --resume, --seeds, or --candidates");
  }
  if (!options.seeds.empty() && !options.candidates.empty()) {
    throw std::runtime_error(
        "--seeds and --candidates are mutually exclusive");
  }
  if (options.candidate_index >= 0 && options.candidates.empty()) {
    throw std::runtime_error(
        "--candidate-index requires --candidates");
  }
  if (options.parent_walk) {
    if (!options.seeds.empty()) {
      throw std::runtime_error(
          "--parent-walk requires --candidates or --resume");
    }
    if (options.contraction_block != 0 ||
        options.radius3_centers != 0 ||
        options.radius3_start >= 0 ||
        options.radius3_stop >= 0 ||
        !options.radius3_positions.empty() ||
        !options.radius3_action_pools.empty() ||
        options.radius4_centers != 0 ||
        !options.radius4_action_pools.empty() ||
        options.radius5_centers != 0 ||
        !options.radius5_action_pools.empty() ||
        options.radius6_centers != 0 ||
        !options.radius6_action_pools.empty() ||
        !options.radius2_positions.empty()) {
      throw std::runtime_error(
          "--parent-walk cannot be combined with contraction or radius three");
    }
  } else if (options.parent_contract_samples != 0 ||
             options.parent_guided_samples != 0 ||
             options.parent_broad_every != 0 ||
             options.parent_archive_failures != 3) {
    throw std::runtime_error(
        "parent sampling options require --parent-walk");
  }
  if (options.contraction_block != 0) {
    if (options.seeds.empty()) {
      throw std::runtime_error(
          "--contract-block requires --seeds");
    }
    if (options.contraction_block < 2 ||
        options.contraction_block > kNetworkLength + 1) {
      throw std::runtime_error(
          "--contract-block is outside the source network");
    }
    const int window_count =
        kNetworkLength + 2 - options.contraction_block;
    const bool contraction_range_set =
        options.contraction_start >= 0 ||
        options.contraction_stop >= 0;
    const bool valid_contraction_range =
        options.contraction_start >= 0 &&
        options.contraction_stop > options.contraction_start &&
        options.contraction_stop <= window_count;
    if (contraction_range_set && !valid_contraction_range) {
      throw std::runtime_error(
          "contraction range must be a nonempty window-start interval");
    }
  } else if (options.contraction_start >= 0 ||
             options.contraction_stop >= 0) {
    throw std::runtime_error(
        "--contract-start/--contract-stop require --contract-block");
  }
  if (options.population == 0 || options.batch == 0 ||
      options.checkpoint_every == 0) {
    throw std::runtime_error("population, batch, and checkpoint interval must be positive");
  }
  if (!options.radius2_positions.empty() &&
      (options.radius2_positions.size() < 2 ||
       options.radius2_positions.back() >= kNetworkLength)) {
    throw std::runtime_error(
        "radius-two positions require at least two valid positions");
  }
  const bool radius3_range_set =
      options.radius3_start >= 0 || options.radius3_stop >= 0;
  const bool radius3_positions_set =
      !options.radius3_positions.empty();
  const bool radius3_action_pools_set =
      !options.radius3_action_pools.empty();
  if (options.radius3_centers > 0 || radius3_range_set ||
      radius3_positions_set || radius3_action_pools_set) {
    const bool valid_range =
        !radius3_positions_set && !radius3_action_pools_set &&
        options.radius3_start >= 0 &&
        options.radius3_stop - options.radius3_start >= 3 &&
        options.radius3_stop <= kNetworkLength;
    const bool valid_positions =
        !radius3_range_set && !radius3_action_pools_set &&
        options.radius3_positions.size() >= 3 &&
        options.radius3_positions.back() < kNetworkLength;
    const bool valid_action_pools =
        !radius3_range_set && !radius3_positions_set &&
        radius3_action_pools_set;
    if (options.radius3_centers == 0 ||
        (!valid_range && !valid_positions && !valid_action_pools)) {
      throw std::runtime_error(
          "radius-three search requires centers > 0 and either a valid "
          "[start, stop) window, at least three explicit positions, or "
          "an action-pool file");
    }
  }
  if ((options.radius4_centers == 0) !=
      options.radius4_action_pools.empty()) {
    throw std::runtime_error(
        "radius-four search requires both centers > 0 and an "
        "action-pool file");
  }
  if (options.radius4_centers > 0 && options.candidates.empty()) {
    throw std::runtime_error(
        "radius-four action pools require --candidates");
  }
  if ((options.radius5_centers == 0) !=
      options.radius5_action_pools.empty()) {
    throw std::runtime_error(
        "radius-five search requires both centers > 0 and an "
        "action-pool file");
  }
  if (options.radius5_centers > 0 && options.candidates.empty()) {
    throw std::runtime_error(
        "radius-five action pools require --candidates");
  }
  if ((options.radius6_centers == 0) !=
      options.radius6_action_pools.empty()) {
    throw std::runtime_error(
        "radius-six search requires both centers > 0 and an "
        "action-pool file");
  }
  if (options.radius6_centers > 0 && options.candidates.empty()) {
    throw std::runtime_error(
        "radius-six action pools require --candidates");
  }
  return options;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    const Options options = parse_options(argc, argv);
    g_objective = options.objective;
    initialize_comparators();
    std::filesystem::create_directories(options.output);
    std::signal(SIGINT, signal_handler);
    std::signal(SIGTERM, signal_handler);

    int device = 0;
    CUDA_CHECK(cudaSetDevice(device));
    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
    std::cout << "GPU: " << properties.name << " (compute "
              << properties.major << '.' << properties.minor << ")\n";
    std::cout << "population=" << options.population
              << " batch=" << options.batch
              << " rng_seed=" << options.random_seed << '\n';

    std::mt19937_64 random(options.random_seed);
    GpuEvaluator evaluator(options.batch);
    std::vector<Individual> population;
    std::uint64_t generation = 0;
    std::uint64_t evaluated = 0;
    double kernel_seconds = 0.0;
    bool found_record = false;
    const auto started = std::chrono::steady_clock::now();

    if (options.parent_walk) {
      return run_parent_walk(
          evaluator, options, random, started);
    }

    if (options.contraction_block != 0) {
      // Mirroring is unnecessary here: every contraction of a mirrored
      // source maps back to an equal-size contraction of the source.
      const std::vector<SeedNetwork> seeds =
          load_seed_networks(options.seeds, false);
      population = search_contiguous_contractions(
          evaluator, seeds, options, random, evaluated,
          kernel_seconds, found_record);
      if (population.empty()) {
        throw std::runtime_error(
            "contraction search produced an empty population");
      }
      const double elapsed =
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() - started)
              .count();
      save_checkpoint(options.output / "checkpoint.txt", 0, random,
                      population);
      write_status(
          options.output, population.front(), 0,
          found_record ? "record-found" : "contraction-complete",
          evaluated, elapsed, kernel_seconds);
      write_best(
          options.output, population.front(), 0,
          found_record ? "record-found" : "contraction-complete",
          evaluated);
      return found_record ? 10 : 0;
    }

    if (!options.resume.empty()) {
      bool needs_rescore = false;
      generation =
          load_checkpoint(options.resume, random, population,
                          needs_rescore);
      if (population.empty()) {
        throw std::runtime_error("checkpoint contains an empty population");
      }
      if (needs_rescore) {
        std::vector<Candidate> checkpoint_candidates;
        checkpoint_candidates.reserve(population.size());
        for (const Individual& individual : population) {
          checkpoint_candidates.push_back(individual.candidate);
        }
        auto rescored = evaluator.evaluate(checkpoint_candidates);
        kernel_seconds += rescored.second / 1000.0;
        evaluated += checkpoint_candidates.size();
        for (std::size_t index = 0; index < population.size(); ++index) {
          population[index].score = rescored.first[index];
        }
        std::sort(population.begin(), population.end(),
                  individual_less);
        std::cout << "rescored legacy checkpoint for behavior metadata\n";
      }
      std::cout << "resumed generation " << generation << " with "
                << population.size() << " candidates; best=("
                << population.front().score.failing_inputs << ","
                << population.front().score.inversion_events << ")\n";
    } else {
      std::vector<Candidate> deletion_bases;
      if (!options.candidates.empty()) {
        deletion_bases = load_target_candidates(
            options.candidates, options.candidate_index,
            options.radius3_action_pools.empty() &&
                options.radius4_action_pools.empty() &&
                options.radius5_action_pools.empty() &&
                options.radius6_action_pools.empty());
        std::cout << "loaded " << deletion_bases.size()
                  << " unique target-length candidate"
                  << (options.radius3_action_pools.empty() &&
                              options.radius4_action_pools.empty() &&
                              options.radius5_action_pools.empty() &&
                              options.radius6_action_pools.empty()
                          ? "+mirror networks\n"
                          : " networks (orientation preserved)\n");
      } else {
        const std::vector<SeedNetwork> seeds =
            load_seed_networks(options.seeds);
        deletion_bases = make_deletion_bases(seeds);
        std::cout << "loaded " << seeds.size()
                  << " unique seed+mirror networks; generated "
                  << deletion_bases.size()
                  << " unique target-length deletions\n";
      }

      for (std::size_t offset = 0; offset < deletion_bases.size();
           offset += options.batch) {
        const std::size_t end =
            std::min(deletion_bases.size(), offset + options.batch);
        std::vector<Candidate> batch(deletion_bases.begin() + offset,
                                     deletion_bases.begin() + end);
        population = score_and_merge(
            evaluator, std::move(population), batch, options, random,
            evaluated, kernel_seconds, found_record, 0.95);
      }
      std::cout << "deletion baseline best=("
                << population.front().score.failing_inputs << ","
                << population.front().score.inversion_events << ")\n";
      save_checkpoint(
          options.output / "deletion_baseline_checkpoint.txt",
          0, random, population);
      write_best(options.output, population.front(), 0,
                 "deletion-baseline", evaluated);

      if (options.exhaustive_radius1 && !found_record) {
        std::cout << "starting exhaustive one-comparator replacement "
                     "neighborhood\n";
        std::vector<Candidate> batch;
        batch.reserve(options.batch);
        std::uint64_t radius_evaluated = 0;
        for (const Candidate& base : deletion_bases) {
          for (int position = 0; position < kNetworkLength; ++position) {
            for (int replacement = 0; replacement < kComparatorCount;
                 ++replacement) {
              if (replacement == base[position]) {
                continue;
              }
              Candidate candidate = base;
              candidate[position] =
                  static_cast<std::uint8_t>(replacement);
              batch.push_back(candidate);
              if (batch.size() == options.batch) {
                const Score old_best = population.front().score;
                population = score_and_merge(
                    evaluator, std::move(population), batch, options,
                    random, evaluated, kernel_seconds, found_record, 0.97);
                radius_evaluated += batch.size();
                batch.clear();
                if (score_less(population.front().score, old_best)) {
                  std::cout << "radius1 evaluated=" << radius_evaluated
                            << " best=("
                            << population.front().score.failing_inputs
                            << ","
                            << population.front().score.inversion_events
                            << ")\n";
                  write_best(options.output, population.front(), 0,
                             "radius1", evaluated);
                }
                if (found_record || g_stop_requested) {
                  break;
                }
              }
            }
            if (found_record || g_stop_requested) break;
          }
          if (found_record || g_stop_requested) break;
        }
        if (!batch.empty() && !found_record && !g_stop_requested) {
          population = score_and_merge(
              evaluator, std::move(population), batch, options, random,
              evaluated, kernel_seconds, found_record, 0.97);
          radius_evaluated += batch.size();
        }
        std::cout << "radius1 complete/evaluated=" << radius_evaluated
                  << " best=("
                  << population.front().score.failing_inputs << ","
                  << population.front().score.inversion_events << ")\n";
      }
    }

    if (!population.empty() && !found_record &&
        population.front().score.failing_inputs <=
            options.intensify_max_failures) {
      std::vector<Individual> centers;
      std::unordered_set<std::uint64_t> center_failure_hashes;
      std::unordered_set<Candidate, CandidateHash> center_genotypes;
      for (const Individual& individual : population) {
        if (centers.size() == options.intensify_centers) {
          break;
        }
        const bool is_new_center = options.genotype_centers
            ? center_genotypes
                  .insert(canonical_mirror_candidate(
                      individual.candidate))
                  .second
            : center_failure_hashes
                  .insert(individual.score.failure_hash)
                  .second;
        if (is_new_center) {
          centers.push_back(individual);
        }
      }
      std::cout << "intensification centers=" << centers.size()
                << " diversity="
                << (options.genotype_centers ? "genotypes" : "masks")
                << "\n";
      for (const Individual& center : centers) {
        if (found_record || g_stop_requested) {
          break;
        }
        population = intensify_best_candidate(
            evaluator, std::move(population), center, options, random,
            generation, evaluated, kernel_seconds, found_record);
      }
    }

    if (!population.empty() && !found_record &&
        options.radius3_centers > 0) {
      std::vector<Individual> centers;
      std::unordered_set<std::uint64_t> center_failure_hashes;
      std::unordered_set<Candidate, CandidateHash> center_genotypes;
      for (const Individual& individual : population) {
        if (centers.size() == options.radius3_centers) {
          break;
        }
        const bool is_new_center = options.genotype_centers
            ? center_genotypes
                  .insert(canonical_mirror_candidate(
                      individual.candidate))
                  .second
            : center_failure_hashes
                  .insert(individual.score.failure_hash)
                  .second;
        if (is_new_center) {
          centers.push_back(individual);
        }
      }
      std::cout << "radius3 centers=" << centers.size()
                << " diversity="
                << (options.genotype_centers ? "genotypes" : "masks")
                << "\n";
      for (const Individual& center : centers) {
        if (found_record || g_stop_requested) {
          break;
        }
        population = intensify_radius3_window(
            evaluator, std::move(population), center, options, random,
            generation, evaluated, kernel_seconds, found_record);
      }
    }

    if (!population.empty() && !found_record &&
        options.radius4_centers > 0) {
      std::vector<Individual> centers;
      std::unordered_set<std::uint64_t> center_failure_hashes;
      std::unordered_set<Candidate, CandidateHash> center_genotypes;
      for (const Individual& individual : population) {
        if (centers.size() == options.radius4_centers) {
          break;
        }
        const bool is_new_center = options.genotype_centers
            ? center_genotypes
                  .insert(canonical_mirror_candidate(
                      individual.candidate))
                  .second
            : center_failure_hashes
                  .insert(individual.score.failure_hash)
                  .second;
        if (is_new_center) {
          centers.push_back(individual);
        }
      }
      std::cout << "radius4 centers=" << centers.size()
                << " diversity="
                << (options.genotype_centers ? "genotypes" : "masks")
                << "\n";
      for (const Individual& center : centers) {
        if (found_record || g_stop_requested) {
          break;
        }
        population = intensify_radius_guided(
            evaluator, std::move(population), center, options, random,
            generation, evaluated, kernel_seconds, found_record,
            options.radius4_action_pools, 4, "radius4-guided");
      }
    }

    if (!population.empty() && !found_record &&
        options.radius5_centers > 0) {
      std::vector<Individual> centers;
      std::unordered_set<std::uint64_t> center_failure_hashes;
      std::unordered_set<Candidate, CandidateHash> center_genotypes;
      for (const Individual& individual : population) {
        if (centers.size() == options.radius5_centers) {
          break;
        }
        const bool is_new_center = options.genotype_centers
            ? center_genotypes
                  .insert(canonical_mirror_candidate(
                      individual.candidate))
                  .second
            : center_failure_hashes
                  .insert(individual.score.failure_hash)
                  .second;
        if (is_new_center) {
          centers.push_back(individual);
        }
      }
      std::cout << "radius5 centers=" << centers.size()
                << " diversity="
                << (options.genotype_centers ? "genotypes" : "masks")
                << "\n";
      for (const Individual& center : centers) {
        if (found_record || g_stop_requested) {
          break;
        }
        population = intensify_radius_guided(
            evaluator, std::move(population), center, options, random,
            generation, evaluated, kernel_seconds, found_record,
            options.radius5_action_pools, 5, "radius5-guided");
      }
    }

    if (!population.empty() && !found_record &&
        options.radius6_centers > 0) {
      std::vector<Individual> centers;
      std::unordered_set<std::uint64_t> center_failure_hashes;
      std::unordered_set<Candidate, CandidateHash> center_genotypes;
      for (const Individual& individual : population) {
        if (centers.size() == options.radius6_centers) {
          break;
        }
        const bool is_new_center = options.genotype_centers
            ? center_genotypes
                  .insert(canonical_mirror_candidate(
                      individual.candidate))
                  .second
            : center_failure_hashes
                  .insert(individual.score.failure_hash)
                  .second;
        if (is_new_center) {
          centers.push_back(individual);
        }
      }
      std::cout << "radius6 centers=" << centers.size()
                << " diversity="
                << (options.genotype_centers ? "genotypes" : "masks")
                << "\n";
      for (const Individual& center : centers) {
        if (found_record || g_stop_requested) {
          break;
        }
        population = intensify_radius_guided(
            evaluator, std::move(population), center, options, random,
            generation, evaluated, kernel_seconds, found_record,
            options.radius6_action_pools, 6, "radius6-guided");
      }
    }

    if (!population.empty()) {
      write_best(options.output, population.front(), generation,
                 "evolution", evaluated);
    }

    Score best_score = population.front().score;
    std::uint64_t stagnation = 0;
    while (!found_record && !g_stop_requested &&
           (options.generations == 0 ||
            generation < options.generations)) {
      ++generation;
      std::vector<Candidate> offspring =
          make_offspring(population, options.batch, stagnation, random);
      population = score_and_merge(
          evaluator, std::move(population), offspring, options, random,
          evaluated, kernel_seconds, found_record, 0.75);

      if (score_less(population.front().score, best_score)) {
        best_score = population.front().score;
        stagnation = 0;
        std::cout << "generation=" << generation << " evaluated="
                  << evaluated << " best=(" << best_score.failing_inputs
                  << "," << best_score.inversion_events << ")\n";
        write_best(options.output, population.front(), generation,
                   "evolution", evaluated);
        if (best_score.failing_inputs <= 8 && !found_record) {
          const Individual center = population.front();
          population = intensify_best_candidate(
              evaluator, std::move(population), center, options, random,
              generation, evaluated, kernel_seconds, found_record);
          if (score_less(population.front().score, best_score)) {
            best_score = population.front().score;
            write_best(options.output, population.front(), generation,
                       "radius2-intensification", evaluated);
          }
        }
      } else {
        ++stagnation;
      }

      if (!found_record && stagnation >= 1000) {
        std::vector<Candidate> broad_offspring =
            make_broad_offspring(population, options.batch, random);
        population = score_and_merge(
            evaluator, std::move(population), broad_offspring, options,
            random, evaluated, kernel_seconds, found_record, 0.10);
        std::cout << "reheat generation=" << generation << " best=("
                  << population.front().score.failing_inputs << ","
                  << population.front().score.inversion_events << ")\n";
        stagnation = 0;
      }

      if (generation % options.checkpoint_every == 0) {
        const double elapsed =
            std::chrono::duration<double>(
                std::chrono::steady_clock::now() - started)
                .count();
        save_checkpoint(options.output / "checkpoint.txt", generation,
                        random, population);
        write_status(options.output, population.front(), generation,
                     "evolution", evaluated, elapsed, kernel_seconds);
        std::cout << "checkpoint generation=" << generation
                  << " stagnation=" << stagnation
                  << " rate=" << std::fixed << std::setprecision(0)
                  << (elapsed > 0.0 ? evaluated / elapsed : 0.0)
                  << " candidates/s\n";
      }
    }

    if (!population.empty()) {
      const double elapsed =
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() - started)
              .count();
      save_checkpoint(options.output / "checkpoint.txt", generation,
                      random, population);
      write_status(options.output, population.front(), generation,
                   found_record ? "record-found" : "stopped", evaluated,
                   elapsed, kernel_seconds);
      write_best(options.output, population.front(), generation,
                 found_record ? "record-found" : "stopped", evaluated);
    }

    return found_record ? 10 : 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << '\n';
    return 1;
  }
}
