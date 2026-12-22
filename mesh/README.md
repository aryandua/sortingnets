# Smaller 128- and 256-input sorting networks

| Complete comparator list | Previous size | New size | Depth of both |
|---|---:|---:|---:|
| [128 inputs](networks/128.json) | [1,409](../dqn-128-1409/) | **1,403** | 30 |
| [256 inputs](networks/256.json) | [3,639](https://github.com/brianpursley/sorting-networks/blob/2f78062b7aaab03e98d42c3788ca2301fce8eaf4/networks/large/Sort_256_3639_38.json) | **3,627** | 38 |

These constructions improve the cited comparator counts at unchanged depth. They establish upper bounds on the minimum size. Optimality is open. Each `[a,b]` in `nw` puts the smaller value on wire `a` and the larger on wire `b`. Wires are zero-based. Depth is the earliest parallel schedule respecting the order on every wire.

## Reproduce on a CPU

From the repository root with Python 3.9+ and GCC or Clang with C++17 support, run

```sh
python3 -m mesh.records
python3 -m mesh.reproduce
python3 -m unittest mesh.test_records
```

The first command checks the actual serialized networks and reports their SHA-256 hashes. The second reruns the [C++ search](search.cpp) with [fixed seeds](reproduce.py) and compares the resulting ordered lists to all three saved fragments. Both work offline. Use `--width 128` or `--width 256` to select one circuit.

For an independent proof, the [SAT checker](../merge58/verify_sat.py) asks whether any binary input produces an adjacent inversion. CaDiCaL returned `UNSAT` for both circuits. This command uses uv, Python 3.10+ and the pinned PySAT package.

```sh
uv run merge58/verify_sat.py mesh/networks/128.json mesh/networks/256.json
```

## How the circuits get smaller

[Section 6.1 of the thesis](../thesis/paper/thesis.pdf#page=36) proposes searching only the states reachable after a known prefix. The local search changes adjacent comparisons on shared wires, occasionally adds a gate, and removes gates that never swap. It accepts a replacement only after testing every reachable binary input. A second pass favors shallow circuits. This search uses no trained model. OpenAI Codex assisted with discovery and implementation.

Sorting both axes of a binary matrix leaves a left-justified pattern of zeros of weakly decreasing row lengths. The search shortens a sorter for the 12,870 such patterns on an 8 × 8 matrix from 221 gates to 219. It then saves two gates at each end of each composed circuit.

- **128 inputs.** Start with the same 784 row and column comparisons as the earlier DQN circuit. Split by column parity, use the new 219-gate sorter twice, then merge at gaps 4, 2 and 1. Each 26-wire end shrinks from 55 to 53 gates. The total is $784 + 2(219) + 185 - 4 = 1403$.
- **256 inputs.** Sort sixteen columns and sixteen rows. Split by both row and column parity, sort each quarter, and apply Totomanov’s 835-gate merger. Each 36-wire end shrinks from 80 to 78 gates. The total is $1920 + 4(219) + 835 - 4 = 3627$.

## Why the structured checks are exhaustive

At 128 inputs the [original verifier](../dqn-128-1409/PROOF.md) checks the prefix and runs the new cleanup on all 735,471 binary patterns with sorted rows and columns.

At 256 inputs [quarter.py](quarter.py) first proves the network before the terminal edits. It tests the row and column sorters and each quarter, then computes the 24,968 possible tuples of four zero counts by appending rows of nonincreasing zero count. These tuples specify every input to the merger.

[records.py](records.py) extracts each terminal region by commuting only disjoint gates. If there are at least 36 zeros, the proven parent must deliver 36 zeros at its low end. The extracted region preserves this count, so its input must already be all zero. We enumerate every sorted matrix with fewer than 36 zeros and verify the new region on its reachable inputs. Reversing wires and complementing bits gives the dual argument for the high end. The checker also compares the entire reconstruction to the serialized list.

Thresholding commutes with all compare-exchanges. Any inversion on totally ordered values would therefore imply an inversion on binary values.

## Sources and licenses

- The [1,411-gate Van Voorhis mesh](../dqn-128-1409/data/mesh128-1974-1411.json) supplies the initial 221-gate subproblem. The [earlier Double DQN search](../dqn-128-1409/) is a separate experiment.
- The 256-wire construction adapts [Anton Totomanov’s quarter split and merger](https://github.com/totomanov/sortforge/tree/0a5271d75d052b102c647645c60c6bed350f314d/records/sorting). The local [835-gate list](data/upstream/Young4_16x16_835_10.json) has the original gate order. See [SortForge’s MIT license](data/upstream/LICENSE.sortforge).
- The [16-wire sorter](../merge58/upstream/Sort_16_60_10.json) comes from [Bert Dobbelaere’s SorterHunter collection](https://github.com/bertdobbelaere/SorterHunter/tree/94a27c5c4a75c7719c2acb247e42fc91c3af6c56/Networks/Sorters). See [its MIT license](../merge58/upstream/LICENSE.SorterHunter).
