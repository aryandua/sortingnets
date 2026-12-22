// Four-wire local rewrites on an explicitly enumerated binary domain.
#include "../merge58/search.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace {
using merge4::Network;
constexpr int kEpochSteps = 2000;
using Score = std::tuple<int, int, int>;

// A high score for a late wire makes it useful to change the shape of a
// region even when a rewrite cannot immediately remove a comparator.
Score score(const Network& gates, int deadline) {
  std::array<int, 64> depth{};
  for (auto [i, j] : gates)
    depth[i] = depth[j] = 1 + std::max(depth[i], depth[j]);
  int late = 0;
  for (int d : depth) late += std::max(0, d - deadline);
  return {int(gates.size()), *std::max_element(depth.begin(), depth.end()),
          late};
}

Network search(merge4::Search& core, const std::vector<uint64_t>& words,
               Network t, int deadline, int steps) {
  const int initial = t.size();
  core.prepare_words(t, 0, words);
  if (!core.check(t)) throw std::runtime_error("invalid starting network");
  core.make_library();

  Network best = t, recent = t;
  Score record = score(t, deadline);
  for (int step = 0; step < steps;) {
    if (step) {
      if (core.pick(9) == 0)
        t = best;
      else if (t.size() > recent.size())
        t = recent;
    }
    // Freeze zero to 30% of the circuit and collapse duplicate outputs.
    int pct = std::max(0, int(core.pick(50)) - 19);
    core.prepare_words(t, pct * t.size() / 100, words);
    int penalty = core.pick(2) ? 6 : 3;
    auto cost = [=](Score s) {
      auto [size, depth, late] = s;
      return (size - initial) * penalty + 0.66 * late + depth;
    };
    double value = cost(score(t, deadline));
    double heat = 2 + core.pick(6);
    int extra = 1 + core.pick(4);
    for (int i = 0; i < kEpochSteps && step < steps; ++i, ++step) {
      if (int(t.size()) <= core.cut) break;
      auto next = t;
      bool add = t.size() < best.size() + extra && core.pick(100) < 17;
      int anchor = core.cut + core.pick(t.size() - core.cut);
      if (!core.propose(next, add, anchor)) continue;
      Score s = score(next, deadline);
      if (s < record) {
        record = s;
        best = next;
      }
      double price = cost(s);
      double temp = 0.6 + heat * (kEpochSteps - i) / kEpochSteps;
      if (price > value &&
          core.pick(1000000) >= 1000000 * std::exp((value - price) / temp))
        continue;
      t.swap(next);
      value = price;
      if (t.size() <= best.size()) recent = t;
    }
    if (best.empty()) break;
  }
  return best;
}
}  // namespace

int main() try {
  merge4::Search core;
  int n, deadline, steps, size, count;
  if (!(std::cin >> n >> core.seed >> deadline >> steps >> size >> count) ||
      n < 4 || n > 64 || !core.seed || deadline < 1 || steps < 1 || size < 1 ||
      size > 260 || count < 1 || count > 1000000)
    throw std::runtime_error("invalid search header");
  core.offsets.back() = n;
  Network gates(size);
  for (auto& [a, b] : gates)
    if (!(std::cin >> a >> b) || a < 0 || a >= b || b >= n)
      throw std::runtime_error("invalid gate");
  std::vector<uint64_t> words(count);
  for (auto& word : words)
    if (!(std::cin >> word) || (n < 64 && (word >> n)))
      throw std::runtime_error("invalid case");
  for (auto [a, b] : search(core, words, gates, deadline, steps))
    std::cout << a << " " << b << "\n";
} catch (const std::exception& e) {
  std::cerr << e.what() << "\n";
  return 1;
}
