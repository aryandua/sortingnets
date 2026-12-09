// Rediscover the 58-wire merge by resynthesizing connected four-wire regions.
// The input from reproduce.py consists of wire arrival times and a valid merge.
#include <cmath>
#include <iostream>
#include <stdexcept>

#include "search.h"

namespace {
using merge4::Network;
Network optimize(merge4::Search& search, Network t, bool shorten) {
  auto score = [&](const Network& x) {
    return search.score(x, shorten ? 20 : 21, shorten ? 256 : 253, shorten);
  };
  search.seed = shorten ? 1658 : 2158;
  search.prepare(t, 0);
  if (!search.check(t)) throw std::runtime_error("invalid starting merge");
  Network best = t;
  int bestcost = score(t);
  for (int epoch = 0; epoch < (shorten ? 168 : 1); epoch++) {
    if (epoch % 60 == 0) t = best;
    int pct = search.pick(60);
    search.prepare(t, pct <= 15 ? 0 : pct * t.size() / 100);
    int cost = score(t);
    int cap = (shorten ? 256 : 253) + search.pick(4);
    int temp = shorten ? 20 + search.pick(780) : 100 + search.pick(1600);
    if (!search.pick(shorten ? 10 : 6)) temp = shorten ? 1600 : 3000;
    int rate = 2 + search.pick(shorten ? 75 : 45);
    Network u;
    for (int iter = 0; iter < 2000; iter++) {
      bool grow = int(t.size()) < cap && !search.pick(rate);
      u = t;
      if (!search.propose(u, grow, search.cut + search.pick(u.size() - search.cut))) continue;
      int value = score(u);
      if (u.size() == 253 && (shorten || value < 512)) {
        std::cerr << (shorten ? "Size" : "Depth") << " pass finished at epoch " << epoch
                  << ", iteration " << iter << "\n";
        return u;
      }
      if (value > cost && std::exp(double(cost - value) / temp) * 1000000 < search.pick(1000000))
        continue;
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
  merge4::Search search;
  constexpr int N = 58;
  search.offsets = {0, 16, 32, 45, N};
  for (auto& mode : search.arrival)
    for (int i = 0; i < N; i++)
      if (!(std::cin >> mode[i]) || mode[i] < 0 || mode[i] > 10) return 1;
  Network t(254);
  for (auto& [a, b] : t)
    if (!(std::cin >> a >> b) || a < 0 || a >= b || b >= N) return 1;
  search.make_library();
  t = optimize(search, t, true);
  t = optimize(search, t, false);
  for (auto [a, b] : t) std::cout << a << " " << b << "\n";
}
