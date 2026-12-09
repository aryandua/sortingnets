# Sorting 57 inputs with 455 comparisons in 20 layers

The [57-input circuit](Sort_57_455_20.json) uses **two fewer comparisons at depth 20** than the [457-comparator entry in Dobbelaere’s December 8, 2026 table](https://github.com/bertdobbelaere/SorterHunter/blob/94a27c5c4a75c7719c2acb247e42fc91c3af6c56/sorting_networks_extended.html). The table also lists 453 comparisons at depth 22, 454 at depth 21 and 465 at depth 19. The improvement is specific to the 20-layer budget. Optimality remains open.

## Verify and replay

Run from the repository root. The first two commands require only Python 3.9 or later. The third checks the entire circuit with CaDiCaL. The fourth requires a C++17 compiler and compares the rediscovered gates, in order, with the archived circuit.

```sh
python3 -m learning.study
python3 -m unittest learning.test_study merge58.test_reproduce
uv run merge58/verify_sat.py learning/Sort_57_455_20.json
python3 -m learning.study --replay
```

The first 205 gates sort consecutive groups of 16, 16, 13 and 12 wires, using 60, 60, 46 and 39 gates respectively. The verifier tests every binary input within each group. It then checks the 250-gate merge for all $17^2\cdot14\cdot13=52{,}598$ combinations of group zero counts. These account for every binary vector that reaches the merge. By the zero-one principle, the circuit sorts arbitrary totally ordered values. The SAT check independently rules out a binary counterexample without assuming this group structure.

The file’s SHA-256 is `29faa2052210062c492bca6fb9da7097330ea37143dfff34af6c5b52191d2445`. Gates send the lower value to the lower-numbered wire. Depth is measured by scheduling each gate immediately after both inputs become available.

## What the policy learns

The thesis trains a deep Q-network to append comparators. Here a small table updated during each run chooses where to edit an existing merge. The [shared search](../merge58/search.h) isolates a connected four-wire region, enumerates replacements, and checks surviving edits on the exact reachable states. Simulated annealing decides which valid edits to keep. The score penalizes late outputs and excess gates, allowing faster group sorters and reflections.

For 57 inputs, the starting circuit has a 249-gate merge and 204 gates in the group sorters. The final circuit spends one additional gate on the merge and one on the faster 13-input sorter. A late output costs at least 512 score units and an excess gate costs 3,000. If the score falls below 512, the replay checks all 256 combinations of group sorters and orientations for a feasible prefix, then measures the actual circuit’s depth.

Both learned policies group candidate gates by position in the merge (blocks of 16) and midpoint of their wires (blocks of 8). Every fourth proposal samples a gate uniformly. Otherwise the policy selects the highest-valued of four draws, breaking ties in draw order. All table values start at zero.

- **Immediate credit** moves the selected value 3% toward the reward. Rejected moves earn zero. An accepted move earns 0.02, plus 0.2 for improving the current score and 0.78 for shrinking the current merge.
- **Delayed credit** rewards an accepted shrink, a new smallest size, or a better best score. It distributes credit across the last 16 accepted moves with a factor of 0.8 per step. The selected value decays by 0.5% on each proposal.
- **Uniform selection** takes one random gate at every step.

## Paired trials

The [96 trials](trials.csv) use the same starting circuits, seed sets, search rules and budgets within each comparison. Each run makes 400,000 proposals, including unsuccessful ones. The size column records the smallest circuit at unrestricted depth. The two hit columns give one-based proposal numbers for a decrease to that size and the first circuit meeting the depth and size budget. Zero means no hit.

| Objective | Uniform | Immediate | Delayed |
|---|---:|---:|---:|
| 57 inputs, at most 455 comparisons in 20 layers | 0/4 | **1/4** | — |
| 58 inputs, recover 463 from 464 | **8/12** | 2/12 | 3/12 |
| 58 inputs, improve on 463 | 0/12 | 0/12 | 0/12 |

The 57-input win came at proposal **93,967** with seed 4. None of the trials improved the unrestricted sizes at 49, 53 or 57 inputs. On the 58-input recovery test, immediate credit increased edit acceptance from 27.3% to 33.3%, yet recovered 463 less often. Seed 1658 was already known to succeed under uniform selection. The delayed rule was added after inspecting the first comparison. These results give no general advantage to learned edits.

To compare a full trial with its saved counters, run the command below. Remove the filters to replay all 38.4 million proposals. The reference used GCC 11.5.0 on x86-64. Floating-point differences across builds can alter the search trajectory.

```sh
python3 -m learning.study --trials --start 453 --mode immediate --seed 4
```

## Sources

- [Brian Pursley](https://github.com/brianpursley/sorting-networks/tree/2f78062b7aaab03e98d42c3788ca2301fce8eaf4) supplied the starting 57-input merge and the 49- and 58-input source networks. See [his MIT license](../merge58/upstream/LICENSE.Pursley) and [component credits](https://github.com/brianpursley/sorting-networks/blob/2f78062b7aaab03e98d42c3788ca2301fce8eaf4/THIRD_PARTY_NOTICES.md).
- Pursley’s 57-input network adapts [Jannik Wiest’s merger](https://github.com/Siekwie/new-sorting-networks-n49-n62/tree/8a4f1e9831a23901b3f707e8b8b6013356c2beee/networks) under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This experiment rewrites that merge and substitutes group sorters. The 49-input control derives from [forgottenl5’s network](https://github.com/forgottenl5/sorting-network-n49/tree/8410561e084a78215ba09baebe53fa85c8c20ae9) under the [MIT license](upstream/LICENSE.forgottenl5).
- The [source lists](upstream/) and [shared group sorters](../merge58/upstream/) are unmodified files from [Bert Dobbelaere’s SorterHunter archive](https://github.com/bertdobbelaere/SorterHunter/tree/94a27c5c4a75c7719c2acb247e42fc91c3af6c56/Networks/Sorters). See the [SorterHunter MIT license](../merge58/upstream/LICENSE.SorterHunter).
