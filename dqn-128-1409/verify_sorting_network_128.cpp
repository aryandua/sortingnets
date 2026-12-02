// Standalone verifier for the 8-by-16 mesh comparator sequence.
#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using Gate = std::pair<int, int>;
using Circuit = std::vector<Gate>;
constexpr int rows = 8;
constexpr int columns = 16;
constexpr int width = rows * columns;
constexpr int first_stage = 480;
constexpr int second_stage = 304;

void require(bool condition, const char* message) {
    if (!condition) throw std::runtime_error(message);
}

Circuit load(const char* path) {
    std::ifstream source(path);
    std::string label;
    int count;
    require(bool(source >> label >> count) && label == "n:" && count == width, "Expected n: 128");
    Circuit gates;
    int a, b;
    char comma;
    while (source >> a) {
        require(bool(source >> comma >> b) && comma == ',', "Expected a,b for each comparison");
        require(a >= 0 && a < b && b < width, "Invalid comparison endpoints");
        gates.emplace_back(a, b);
    }
    require(source.eof(), "Unexpected text after comparison list");
    require(gates.size() > first_stage + second_stage, "Missing cleanup stage");
    return gates;
}

void verify_small(const Circuit& gates, int n) {
    for (unsigned input = 0; input < (1u << n); ++input) {
        unsigned state = input;
        for (auto [a, b] : gates) {
            if ((state >> a & 1u) && !(state >> b & 1u))
                state ^= (1u << a) | (1u << b);
        }
        // For a sorted nonzero word, adding the lowest one carries past the final wire.
        unsigned first = state & (0u - state);
        require(!state || state + first == (1u << n), "A prefix sorter fails a binary input");
    }
}

struct RankVerifier {
    const Circuit& cleanup;
    std::array<int, columns> heights{};
    std::array<std::uint64_t, width> batch{};
    std::array<std::uint64_t, width> target{};
    int used = 0;
    int tested = 0;

    void verify_batch() {
        for (auto [a, b] : cleanup) {
            auto x = batch[a], y = batch[b];
            batch[a] = x & y;
            batch[b] = x | y;
        }
        require(batch == target, "Cleanup fails a reachable binary rank case");
        batch.fill(0);
        target.fill(0);
        used = 0;
    }

    void visit(int column, int maximum, int zeros) {
        if (column < columns) {
            for (int height = 0; height <= maximum; ++height) {
                heights[column] = height;
                visit(column + 1, height, zeros + height);
            }
            return;
        }
        const auto bit = std::uint64_t{1} << used;
        for (int c = 0; c < columns; ++c) {
            for (int r = heights[c]; r < rows; ++r) batch[r * columns + c] |= bit;
        }
        for (int i = zeros; i < width; ++i) target[i] |= bit;
        ++tested;
        if (++used == 64) verify_batch();
    }
};

int main(int argc, char** argv) try {
    require(argc == 2, "Usage: verify_sorting_network_128 <comparator-file>");
    Circuit gates = load(argv[1]);
    std::array<Circuit, rows> row_sorters;
    std::array<Circuit, columns> column_sorters;
    for (int i = 0; i < first_stage; ++i) {
        auto [a, b] = gates[i];
        require(a / columns == b / columns, "First prefix crosses rows");
        row_sorters[a / columns].emplace_back(a % columns, b % columns);
    }
    for (int i = first_stage; i < first_stage + second_stage; ++i) {
        auto [a, b] = gates[i];
        require(a % columns == b % columns, "Second prefix crosses columns");
        column_sorters[a % columns].emplace_back(a / columns, b / columns);
    }
    for (const auto& sorter : row_sorters) verify_small(sorter, columns);
    for (const auto& sorter : column_sorters) verify_small(sorter, rows);

    // The set of zeros in column c+1 is a subset of that in column c after
    // sorting rows. Sorting the columns therefore yields nonincreasing heights.
    Circuit cleanup(gates.begin() + first_stage + second_stage, gates.end());
    RankVerifier verifier{cleanup};
    verifier.visit(0, rows, 0);
    if (verifier.used) verifier.verify_batch();
    require(verifier.tested == 735471, "Wrong number of mesh rank cases");

    std::array<int, width> levels{};
    for (auto [a, b] : gates) levels[a] = levels[b] = 1 + std::max(levels[a], levels[b]);
    std::cout << "VERIFIED " << width << " inputs, " << gates.size() << " comparators, depth "
              << *std::max_element(levels.begin(), levels.end()) << ", " << verifier.tested
              << " exhaustive mesh rank cases\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
