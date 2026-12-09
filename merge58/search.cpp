// Rediscover the 58-wire merge by resynthesizing connected four-wire regions.
// The input from reproduce.py consists of wire arrival times and a valid merge.
#include <algorithm>
#include <array>
#include <bitset>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <set>
#include <stdexcept>
#include <utility>
#include <vector>

namespace {
constexpr int N = 58;
constexpr int offsets[] = {0, 16, 32, 45, 58};
using Gate = std::pair<int, int>;
using Network = std::vector<Gate>;
using Wires = std::array<int, 4>;
using Map = std::array<uint8_t, 16>;
using Bits = std::bitset<512>;
using Batch = std::array<Bits, N>;

// Xorshift64 with explicit range reduction for deterministic replay.
uint64_t seed;
unsigned pick(unsigned n) {
  seed ^= seed << 13;
  seed ^= seed >> 7;
  seed ^= seed << 17;
  return (uint64_t(uint32_t(seed >> 16)) * n) >> 32;
}

struct Circuit {
  Network gates;
  Wires perm;
  Map function;
};
std::array<std::vector<Circuit>, 8> library;
std::array<std::vector<int>, 5> by_weight;

// Keep a shortest ascending circuit for each map on binary words. Apply
// each of the 24 outgoing wire permutations to each representative.
void make_library() {
  Map identity;
  std::iota(identity.begin(), identity.end(), 0);
  for (int u : identity) by_weight[__builtin_popcount(u)].push_back(u);
  std::set<Map> seen;
  std::vector<Circuit> queue = {{{}, {0, 1, 2, 3}, identity}};
  for (size_t i = 0; i < queue.size(); ++i) {
    Circuit c = queue[i];
    do {
      Circuit d = c;
      for (int u : identity) {
        d.function[u] = 0;
        for (int k = 0; k < 4; k++) d.function[u] |= ((c.function[u] >> c.perm[k]) & 1) << k;
      }
      library[c.gates.size()].push_back(d);
    } while (std::next_permutation(c.perm.begin(), c.perm.end()));
    if (c.gates.size() == 5) continue;
    for (int a = 0; a < 4; a++)
      for (int b = a + 1; b < 4; b++) {
        Circuit d = c;
        for (auto& x : d.function)
          if (((x >> a) & ~(x >> b)) & 1) x ^= (1 << a) | (1 << b);
        if (!seen.insert(d.function).second) continue;
        d.gates.emplace_back(a, b);
        queue.push_back(d);
      }
  }
}

uint64_t mask(Gate g) { return (1ULL << g.first) | (1ULL << g.second); }
int cut;
std::vector<Batch> batches;

// Collapse the sorted-block product to the distinct words reaching the cut.
void prepare(const Network& merge, int fixed) {
  std::vector<uint64_t> words{0};
  for (int group = 0; group < 4; group++) {
    size_t stride = words.size();
    for (int w = offsets[group + 1] - 1; w >= offsets[group]; w--) {
      size_t end = words.size();
      for (size_t i = end - stride; i < end; i++) words.push_back(words[i] | (1ULL << w));
    }
  }
  cut = fixed;
  for (int k = 0; k < cut; k++) {
    auto [i, j] = merge[k];
    for (auto& m : words) {
      uint64_t flip = (m >> i) & (~m >> j) & 1;
      m ^= (flip << i) | (flip << j);
    }
  }
  std::sort(words.begin(), words.end());
  words.erase(std::unique(words.begin(), words.end()), words.end());
  for (int i = words.size(); i > 0; i--) std::swap(words[i - 1], words[pick(i)]);
  batches.assign((words.size() + 511) / 512, Batch{});
  for (size_t i = 0; i < words.size(); i++)
    for (uint64_t m = words[i]; m; m &= m - 1) batches[i / 512][__builtin_ctzll(m)].set(i % 512);
}

void simulate(Batch& d, const Network& t, int from, int end, bool* used = nullptr) {
  for (int k = from; k < end; k++) {
    auto [a, b] = t[k];
    Bits old = d[a];
    if (used) used[k] |= (d[a] & ~d[b]).any();
    d[a] &= d[b];
    d[b] |= old;
  }
}
Bits inversions(const Batch& d) {
  Bits bad;
  for (int i = 1; i < N; i++) bad |= d[i - 1] & ~d[i];
  return bad;
}

// Exact test. Remove gates that never swap. A failing batch moves closer to
// the front so that it can reject subsequent edits cheaply.
bool check(Network& t) {
  std::array<bool, 264> used{};
  if (t.size() > used.size()) throw std::runtime_error("too many comparators");
  for (size_t h = 0; h < batches.size(); h++) {
    Batch d = batches[h];
    simulate(d, t, cut, t.size(), used.data());
    if (inversions(d).any()) {
      if (h) std::swap(batches[h / 2], batches[h]);
      return false;
    }
  }
  int j = cut;
  for (int k = cut; k < int(t.size()); k++)
    if (used[k]) t[j++] = t[k];
  t.resize(j);
  return true;
}

struct Region {
  int lo, hi;
  Wires wires;
};
// Only move a gate across other gates that are disjoint from it.
bool isolate(Network& t, Region& r) {
  int lo = cut + pick(t.size() - cut), hi = lo + 1;
  uint64_t m = mask(t[lo]);
  while (true) {
    bool full = __builtin_popcountll(m) == 4;
    int candidates[8], count = 0;
    for (int dir : {1, -1}) {
      uint64_t blocked = 0;
      for (int k = dir > 0 ? hi : lo - 1; k >= cut && k < int(t.size()) && (m & ~blocked);
           k += dir) {
        uint64_t gate = mask(t[k]);
        if ((gate & m) && !(gate & blocked) && !(full && (gate & ~m))) candidates[count++] = k;
        if (!full || (gate & m)) blocked |= gate;
      }
    }
    if (!count) break;
    int i = candidates[pick(count)];
    m |= mask(t[i]);
    if (i < lo) {
      std::rotate(t.begin() + i, t.begin() + i + 1, t.begin() + lo);
      lo--;
    } else {
      std::rotate(t.begin() + hi, t.begin() + i, t.begin() + i + 1);
      hi++;
    }
  }
  if (__builtin_popcountll(m) != 4 || hi - lo > 6) return false;
  r = {lo, hi, {}};
  for (int& w : r.wires) {
    w = __builtin_ctzll(m);
    m &= m - 1;
  }
  return true;
}

using Filter = std::array<unsigned, 16>;
// For each observed local input, reject outputs that break the surrounding
// network. At fixed Hamming weight there are at most six to try.
void exclude(Batch pre, const Network& t, Region r, Filter& forbidden) {
  simulate(pre, t, cut, r.lo);
  Bits input[16], pop[5];
  input[0].set();
  for (int j = 0; j < 4; j++)
    for (int u = 0; u < (1 << j); u++) {
      input[u | (1 << j)] = input[u] & pre[r.wires[j]];
      input[u] &= ~pre[r.wires[j]];
    }
  for (int u = 0; u < 16; u++) pop[__builtin_popcount(u)] |= input[u];
  for (int x = 0; x < 6; x++) {
    auto alternate = [x](int k) { return by_weight[k][x % by_weight[k].size()]; };
    Batch d = pre;
    for (int j = 0; j < 4; j++) {
      Bits v = pop[4];
      for (int k = 1; k < 4; k++)
        if (alternate(k) & (1 << j)) v |= pop[k];
      d[r.wires[j]] = v;
    }
    simulate(d, t, r.hi, t.size());
    Bits bad = inversions(d);
    for (int u = 0; u < 16; u++)
      if ((input[u] & bad).any()) forbidden[u] |= 1u << alternate(__builtin_popcount(u));
  }
}

bool try_circuit(Network& t, Region r, const Circuit& c) {
  Network q;
  q.reserve(t.size() + 1);
  q.insert(q.end(), t.begin(), t.begin() + r.lo);
  for (auto [a, b] : c.gates) q.emplace_back(r.wires[a], r.wires[b]);

  // Propagate the proposed permutation, restoring ascending directions.
  std::array<int, N> loc;
  std::iota(loc.begin(), loc.end(), 0);
  for (int j = 0; j < 4; j++) loc[r.wires[j]] = r.wires[c.perm[j]];
  for (int k = r.hi; k < int(t.size()); k++) {
    auto [a, b] = t[k];
    if (loc[a] > loc[b]) std::swap(loc[a], loc[b]);
    q.emplace_back(loc[a], loc[b]);
  }
  if (!std::is_sorted(loc.begin(), loc.end()) || q == t || !check(q) || q == t) return false;
  q.swap(t);
  return true;
}

bool propose(Network& t, bool grow) {
  Region r;
  if (!isolate(t, r)) return false;
  Filter forbidden{};
  exclude(batches.front(), t, r, forbidden);
  if (batches.size() > 1) exclude(batches[pick(batches.size())], t, r, forbidden);
  int len = r.hi - r.lo;
  for (int k : {len - 1, len + grow}) {
    const auto& options = library[k];
    if (options.empty()) continue;
    int count = options.size();
    int stride = pick(count);
    while (std::gcd(stride, count) != 1) stride++;
    int index = pick(count);
    for (int i = 0; i < count; i++) {
      index += stride;
      if (index >= count) index -= count;
      const auto& c = options[index];
      bool allowed = true;
      for (int u = 1; u < 15; u++)
        if (forbidden[u] & (1u << c.function[u])) {
          allowed = false;
          break;
        }
      if (!allowed) continue;
      if (try_circuit(t, r, c)) return true;
      if (batches.size() > 1) exclude(batches.front(), t, r, forbidden);
    }
  }
  return false;
}

int arrival[2][N];
// Candidate budgets are 466 gates at depth 20 in the first pass, then 463
// at depth 21. Either order of each sorter (original or reflected) works.
int score(const Network& t, bool shorten) {
  int remaining[N]{};
  for (auto i = t.rbegin(); i != t.rend(); ++i) {
    auto [a, b] = *i;
    remaining[a] = remaining[b] = std::max(remaining[a], remaining[b]) + 1;
  }
  std::array<int, 4> gain;
  int total = 0;
  for (int g = 0; g < 4; g++) {
    int cost[4]{};
    for (int i = offsets[g]; i < offsets[g + 1]; i++) {
      int opposite = offsets[g] + offsets[g + 1] - 1 - i;
      for (int k = 0; k < 4; k++) {
        int d = remaining[i] + arrival[k / 2][k % 2 ? opposite : i] - (shorten ? 20 : 21);
        cost[k] += d > 0 ? 512 * d * d : d == 0 ? 5 : d == -1 ? 1 : 0;
      }
    }
    int smallest = std::min(cost[0], cost[1]);
    total += smallest;
    gain[g] = smallest - std::min(cost[2], cost[3]);
  }
  if (!shorten) return total + 3000 * (int(t.size()) - 253);
  // Spend unused budget on faster group sorters where they help most.
  std::sort(gain.rbegin(), gain.rend());
  int spare = 256 - int(t.size());
  for (int saving : gain) {
    if (spare > 0 && saving > 0) {
      total -= saving;
      --spare;
    } else if (saving > 3000)
      total -= saving - 3000;
  }
  return total + 3000 * std::max(-spare, 0);
}

Network optimize(Network t, bool shorten) {
  seed = shorten ? 1658 : 2158;
  prepare(t, 0);
  if (!check(t)) throw std::runtime_error("invalid starting merge");
  Network best = t;
  int bestcost = score(t, shorten);
  for (int epoch = 0; epoch < (shorten ? 168 : 1); epoch++) {
    if (epoch % 60 == 0) t = best;
    int pct = pick(60);
    prepare(t, pct <= 15 ? 0 : pct * t.size() / 100);
    int cost = score(t, shorten);
    int cap = (shorten ? 256 : 253) + pick(4);
    int temp = shorten ? 20 + pick(780) : 100 + pick(1600);
    if (!pick(shorten ? 10 : 6)) temp = shorten ? 1600 : 3000;
    int rate = 2 + pick(shorten ? 75 : 45);
    Network u;
    for (int iter = 0; iter < 2000; iter++) {
      bool grow = int(t.size()) < cap && !pick(rate);
      u = t;
      if (!propose(u, grow)) continue;
      int value = score(u, shorten);
      if (u.size() == 253 && (shorten || value < 512)) {
        std::cerr << (shorten ? "Size" : "Depth") << " pass finished at epoch " << epoch
                  << ", iteration " << iter << "\n";
        return u;
      }
      if (value > cost && std::exp(double(cost - value) / temp) * 1000000 < pick(1000000)) continue;
      t.swap(u);
      cost = value;
      if (cost <= bestcost && (shorten || t.size() == 253)) {
        best = t;
        bestcost = cost;
      }
    }
  }
  throw std::runtime_error("search did not reproduce the archived result");
}
}  // namespace

int main() {
  for (auto& mode : arrival)
    for (int& t : mode)
      if (!(std::cin >> t) || t < 0 || t > 10) return 1;
  Network t(254);
  for (auto& [a, b] : t)
    if (!(std::cin >> a >> b) || a < 0 || a >= b || b >= N) return 1;
  make_library();
  t = optimize(t, true);
  t = optimize(t, false);
  for (auto [a, b] : t) std::cout << a << " " << b << "\n";
}
