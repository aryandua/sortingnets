// Local search on the binary states reachable at a circuit boundary.
// Build with a C++17 GCC or Clang compiler. Independent checks are in
// records.py.
#include <algorithm>
#include <array>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

namespace {
using Gate = std::pair<int, int>;
using Net = std::vector<Gate>;
// The fixed batch size makes witness promotion reproducible across SIMD widths.
using Bits = uint64_t __attribute__((vector_size(64)));
constexpr int kWidth = 64;
constexpr int kBatch = 512;
struct Batch {
  Bits in[kWidth]{};
  Bits out[kWidth]{};
};

struct Search {
  int width, focus;
  std::mt19937 gen;
  std::vector<Batch> tests;

  int draw(int bound) { return (static_cast<uint64_t>(gen()) * bound) >> 32; }

  // Reproduce the paired Fisher-Yates shuffle of the discovery run. Spelling
  // out the bounded draws avoids depending on the STL implementation.
  uint32_t uniform(uint32_t bound) {
    uint64_t value;
    do {
      value = static_cast<uint64_t>(gen()) * bound;
    } while (static_cast<uint32_t>(value) < (0u - bound) % bound);
    return value >> 32;
  }

  void pack(std::vector<uint64_t> cases) {
    int size = cases.size(), i = 1;
    if (size % 2 == 0) std::swap(cases[i++], cases[uniform(2)]);
    for (; i < size; i += 2) {
      auto pair = uniform((i + 1u) * (i + 2u));
      std::swap(cases[i], cases[pair / (i + 2)]);
      std::swap(cases[i + 1], cases[pair % (i + 2)]);
    }
    tests.resize((size + kBatch - 1) / kBatch);
    for (i = 0; i < size; ++i) {
      auto& batch = tests[i / kBatch];
      int lane = (i % kBatch) / 64;
      uint64_t mask = uint64_t{1} << (i % 64);
      int zeros = width - __builtin_popcountll(cases[i]);
      for (int w = 0; w < width; ++w) {
        if ((cases[i] >> w) & 1) batch.in[w][lane] |= mask;
        if (w >= zeros) batch.out[w][lane] |= mask;
      }
    }
  }

  // Swap a counterexample into the first batch, keeping the set of tests
  // intact.
  void promote(Batch& batch, int lane, int bit) {
    int slot = draw(kBatch), x = slot / 64, y = slot % 64;
    auto exchange = [=](Bits& dst, Bits& src) {
      if (((dst[x] >> y) ^ (src[lane] >> bit)) & 1) {
        dst[x] ^= uint64_t{1} << y;
        src[lane] ^= uint64_t{1} << bit;
      }
    };
    for (int i = 0; i < width; ++i) {
      exchange(tests[0].in[i], batch.in[i]);
      exchange(tests[0].out[i], batch.out[i]);
    }
  }

  bool valid(Net& net, bool prune) {
    alignas(64) Bits wire[kWidth];
    std::array<bool, 1024> used{};
    for (auto& batch : tests) {
      std::copy_n(batch.in, width, wire);
      for (size_t k = 0; k < net.size(); ++k) {
        auto [a, b] = net[k];
        Bits lo = wire[a], hi = wire[b];
        wire[a] = lo & hi;
        wire[b] = lo | hi;
        if (prune && !used[k]) {
          Bits delta = lo ^ wire[a];
          uint64_t moved = 0;
          for (int m = 0; m < 8; ++m) moved |= delta[m];
          used[k] = moved != 0;
        }
      }
      Bits bad{};
      for (int w = 0; w < width; ++w) bad |= wire[w] ^ batch.out[w];
      for (int m = 0; m < 8; ++m) {
        if (!bad[m]) continue;
        if (&batch != &tests[0]) promote(batch, m, __builtin_ctzll(bad[m]));
        return false;
      }
    }
    if (prune) {
      for (int i = static_cast<int>(net.size()) - 1; i >= 0; --i)
        if (!used[i]) net.erase(net.begin() + i);
    }
    return true;
  }

  static int common(Gate p, Gate q) {
    if (p.first == q.first || p.first == q.second) return p.first;
    if (p.second == q.first || p.second == q.second) return p.second;
    return -1;
  }

  bool mutate(Net& net, int extra) {
    int size = net.size(), i = draw(size);
    if (focus < width && draw(100) < 95) {
      for (int k = 0; k < 15 && net[i].first >= focus; ++k) i = draw(size);
    }
    int move = draw(100);
    if (move < 8) {
      net.erase(net.begin() + i);
    } else if (move < 16) {
      auto [s, t] = net[i];
      if (draw(2)) std::swap(s, t);
      int distance = 1 << draw(5);
      t += draw(2) ? distance : -distance;
      if (t < 0 || t >= width || s == t) return false;
      Gate g = std::minmax(s, t);
      if (draw(5) == 0 && extra < 2)
        net.insert(net.begin() + i, g);
      else
        net[i] = g;
    } else {
      // Commute through disjoint comparisons to find a three-wire circuit.
      int dir = draw(2) * 2 - 1, j = i + dir;
      while (j >= 0 && j < size && common(net[i], net[j]) < 0) j += dir;
      if (j < 0 || j >= size) return false;
      Gate p = net[i], q = net[j];
      net.erase(net.begin() + i);
      if (p == q) return true;
      if (dir == 1)
        --j;
      else
        std::swap(p, q);
      int m = common(p, q);
      int u = p.first + p.second - m, v = q.first + q.second - m;
      Gate choices[] = {p, q, std::minmax(u, v)};
      // Pick one of the other five ordered pairs without repetitions.
      int key = 1 + draw(5), left = key / 2, right = key % 2;
      if (right >= left) ++right;
      net[j] = choices[right];
      net.insert(net.begin() + j, choices[left]);
      if (move > 94 && extra < 2) {
        net.insert(net.begin() + j + 2,
                   choices[draw(2) ? left : 3 - left - right]);
      }
    }
    return true;
  }

  auto score(const Net& net, bool depth) const {
    int level[kWidth]{}, top = 0, weight = 0;
    if (depth) {
      for (auto [a, b] : net)
        level[a] = level[b] = 1 + std::max(level[a], level[b]);
      top = *std::max_element(level, level + width);
      for (int k = 0; k < width; ++k)
        weight += 1 << std::max(0, 10 + level[k] - top);
    }
    return std::make_tuple(net.size(), top, weight);
  }

  Net run(Net current, int steps, bool depth) {
    if (!valid(current, true))
      throw std::runtime_error("seed fails a reachable state");
    Net best = current, result = current;
    auto low = score(best, depth);
    int off_best = 0, worse = 0;
    for (int step = 0; step < steps && !current.empty(); ++step) {
      Net next = current;
      if (!mutate(next, current.size() - best.size())) continue;
      if (!valid(next, next.size() >= current.size()) || current == next)
        continue;
      if (next.size() > current.size() && draw(10)) continue;
      auto value = score(next, depth);
      if (depth && value > low) {
        if (++worse > 500) {
          worse = 0;
          current = best;
          continue;
        }
        int gap = std::get<1>(value) - std::get<1>(low);
        if (gap >= 2 || (gap > 0 && draw(5))) continue;
      }
      if (value < low) {
        low = value;
        result = next;
        worse = 0;
      }
      if (value == low) {
        best = next;
        off_best = 0;
      }
      if (++off_best > 250) {
        current = best;
        off_best = 0;
      } else
        current = std::move(next);
    }
    return result;
  }
};
}  // namespace

// The driver supplies one search problem as whitespace-delimited integers.
int main() try {
  int n, focus, steps, depth, size, count;
  uint32_t seed;
  if (!(std::cin >> n >> focus >> seed >> steps >> depth >> size >> count) ||
      n < 2 || n > kWidth || focus < 1 || focus > n || steps < 0 ||
      (depth != 0 && depth != 1) || size < 1 || size > 1022 || count < 1 ||
      count > 65535)
    throw std::runtime_error("invalid search header");
  Net net(size);
  for (auto& [a, b] : net) {
    if (!(std::cin >> a >> b) || a < 0 || a >= b || b >= n)
      throw std::runtime_error("invalid comparator");
  }
  std::vector<uint64_t> cases(count);
  for (auto& word : cases) {
    if (!(std::cin >> word) || (n < 64 && (word >> n)))
      throw std::runtime_error("invalid binary test case");
  }
  Search search{n, focus, std::mt19937(seed), {}};
  search.pack(std::move(cases));
  for (auto [a, b] : search.run(net, steps, depth))
    std::cout << a << ' ' << b << '\n';
} catch (const std::exception& e) {
  std::cerr << e.what() << '\n';
  return 1;
}
