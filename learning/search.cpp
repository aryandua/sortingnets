// Online action values for choosing where to start a four-wire rewrite.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <string>

#include "../merge58/search.h"

namespace {
using merge4::Network;
using merge4::Search;

enum class Mode { kUniform, kImmediate, kDelayed };

struct Policy {
  Mode mode;
  double values[17][8]{};
  double* active = nullptr;
  std::array<double*, 16> trace{};

  // Bucket by position in the merge and midpoint of the gate's two wires.
  // Stop the random stream at the selected draw. Uniform selection, and
  // ties across all four values, reproduce the original draw exactly.
  int choose(Search& search, const Network& t, int iter) {
    int count = (mode == Mode::kUniform || iter % 4 == 0) ? 1 : 4;
    int anchor = 0;
    uint64_t saved = 0;
    active = nullptr;
    for (int k = 0; k < count; ++k) {
      int index = search.cut + search.pick(t.size() - search.cut);
      auto [a, b] = t[index];
      double& val = values[index / 16][(a + b) / 16];
      if (!active || val > *active) {
        anchor = index;
        active = &val;
        saved = search.seed;
      }
    }
    search.seed = saved;
    return anchor;
  }

  void update(bool accepted, bool shrank = false, bool improved = false, bool record = false,
              int gain = 0) {
    if (mode == Mode::kImmediate) {
      double reward = accepted ? 0.02 + 0.2 * improved + 0.78 * shrank : 0;
      *active += 0.03 * (reward - *active);
    } else if (mode == Mode::kDelayed) {
      *active *= 0.995;
      if (!accepted) return;
      std::rotate(trace.rbegin(), trace.rbegin() + 1, trace.rend());
      trace[0] = active;
      double reward = 4 * record + std::clamp(gain / 1024.0, 0.0, 1.0) + shrank;
      if (reward > 0)
        for (auto* value : trace) {
          if (value) *value += reward;
          reward *= 0.8;
        }
    }
  }
};

void run(Search& search, Network t, Mode mode, int epochs, int depth, int budget) {
  search.make_library();
  search.prepare(t, 0);
  if (!search.check(t)) throw std::runtime_error("invalid starting merge");
  Policy policy{mode};
  auto score = [&](const Network& g) { return search.score(g, depth, budget, true); };
  Network best = t, smallest = t, witness;
  int bestcost = score(t);
  int legal = 0, accepted = 0, shrinks = 0, improvements = 0, size_hit = 0, depth_hit = 0;
  for (int epoch = 0; epoch < epochs; ++epoch) {
    if (epoch % 60 == 0) {
      t = best;
      policy.trace = {};
    }
    int pct = search.pick(60);
    search.prepare(t, pct <= 15 ? 0 : pct * t.size() / 100);
    int cost = score(t);
    int cap = budget + search.pick(4);
    int temp = 20 + search.pick(780);
    if (!search.pick(10)) temp = 1600;
    int rate = 2 + search.pick(75);
    Network u;
    for (int j = 0; j < 2000; ++j) {
      bool grow = int(t.size()) < cap && !search.pick(rate);
      u = t;
      if (!search.propose(u, grow, policy.choose(search, t, j))) {
        policy.update(false);
        continue;
      }
      ++legal;
      int value = score(u);
      // Record both objectives before annealing can reject a valid edit.
      if (value < 512 && witness.empty()) {
        witness = u;
        depth_hit = epoch * 2000 + j + 1;
      }
      bool record = u.size() < smallest.size();
      if (record) {
        smallest = u;
        size_hit = epoch * 2000 + j + 1;
      }
      if (value > cost && std::exp(double(cost - value) / temp) * 1000000 < search.pick(1000000)) {
        policy.update(false);
        continue;
      }
      ++accepted;
      bool shrank = u.size() < t.size(), better = value < cost;
      shrinks += shrank;
      improvements += better;
      policy.update(true, shrank, better, record, bestcost - value);
      t.swap(u);
      cost = value;
      if (cost <= bestcost) {
        best = t;
        bestcost = cost;
      }
    }
  }
  std::cout << legal << " " << accepted << " " << shrinks << " " << improvements << " " << bestcost
            << " " << size_hit << " " << depth_hit << "\n";
  for (auto [a, b] : smallest) std::cout << a << " " << b << "\n";
  std::cout << "\n";
  for (auto [a, b] : witness) std::cout << a << " " << b << "\n";
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 4) return 1;
  Search search;
  search.seed = std::stoull(argv[1]);
  int epochs = std::stoi(argv[2]);
  std::string policy = argv[3];
  Mode mode;
  if (policy == "uniform")
    mode = Mode::kUniform;
  else if (policy == "immediate")
    mode = Mode::kImmediate;
  else if (policy == "delayed")
    mode = Mode::kDelayed;
  else
    return 1;
  if (!search.seed || epochs < 1 || epochs > 1000000) return 1;
  int depth, budget;
  if (!(std::cin >> depth >> budget) || depth <= 0 || depth > 64 || budget <= 0 || budget > 260)
    return 1;
  for (int j = 1; j <= 4; j++) {
    int width;
    if (!(std::cin >> width) || width < 1 || width > 16) return 1;
    search.offsets[j] = search.offsets[j - 1] + width;
  }
  int n = search.offsets.back();
  for (auto& times : search.arrival)
    for (int i = 0; i < n; i++)
      if (!(std::cin >> times[i]) || times[i] < 0 || times[i] > 10) return 1;
  Network t;
  int a, b;
  while (std::cin >> a) {
    if (!(std::cin >> b) || a < 0 || a >= b || b >= n) return 1;
    t.emplace_back(a, b);
  }
  if (t.empty() || t.size() > 260 || !std::cin.eof()) return 1;
  run(search, t, mode, epochs, depth, budget);
}
