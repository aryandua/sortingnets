# sortingnets

## Search across 32–64 inputs

Two new full sorters improve the smallest comparator counts in [Dobbelaere’s December 8, 2026 collection](https://github.com/bertdobbelaere/SorterHunter/tree/94a27c5c4a75c7719c2acb247e42fc91c3af6c56/Networks/Sorters). A third result improves a count at fixed depth.

| Inputs | Objective | Prior size / layers | New size / layers | Reproduce |
|---:|---|---:|---:|---|
| [43](reductions/Sort_43_302_19.json) | Smallest size | 303 / 19 | **302 / 19** | [Wire removal and rewrites](reductions/README.md) |
| [59](merge59/Sort_59_475_23.json) | Smallest size | 476 / 20 | **475 / 23** | [Four-way merge](merge59/README.md) |
| [57](learning/Sort_57_455_20.json) | At most 20 layers | 457 / 20 | **455 / 20** | [Learned edit selection](learning/README.md) |

The 59-input circuit trades three extra layers for one fewer comparator. At 57 inputs the smallest unrestricted count remains 453 in 22 layers. The guides include independent exhaustive and SAT checks of all three ordered comparator lists. Optimality remains open.

A [control across all 33 widths](sweep/README.md) found no improvement by deleting a single comparator or bypassing two consecutive comparisons on a shared wire. The [96-run comparison](learning/README.md#paired-trials) found no consistent advantage to learning which comparison to edit. It did yield the 20-layer result at 57. OpenAI Codex assisted with the searches, proofs and implementation.

## 58-input sorting network

The [complete circuit](merge58/Sort_58_463_21.json) sorts 58 inputs with **463 comparators in 21 layers**. It saves one comparison at the same depth as [Brian Pursley’s 464-comparator network](https://github.com/bertdobbelaere/SorterHunter/blob/94a27c5c4a75c7719c2acb247e42fc91c3af6c56/Networks/Sorters/Sort_58_464_21.json). The four group sorters use 210 comparisons and the merge uses 253.

[![58-input network with four group sorters in teal and the merge in orange](merge58/network-58.svg)](merge58/network-58.svg)

[Reproduce the CPU search and verify the circuit](merge58/README.md). The search uses four-wire rewrites and simulated annealing. The result establishes an upper bound of 463. The minimum remains open.

## 128- and 256-input networks

| Full network | Comparators | Layers | Comparisons saved at the same depth |
|---|---:|---:|---:|
| [128 inputs](mesh/networks/128.json) | **1,403** | 30 | 6 |
| [256 inputs](mesh/networks/256.json) | **3,627** | 38 | 12 |

[Search code, proofs and comparison sources](mesh/README.md). Both networks use a shorter circuit for sorting an 8 × 8 matrix whose rows and columns are already sorted. The CPU search is independent of the earlier learned policy.

## Thesis

**Autonomous Discovery of Sorting Networks with Deep Reinforcement Learning**
Aryan Dua, Turing Scholars honors thesis, University of Texas at Austin, December 2025 (HR-25-35).

- PDF: [thesis/paper/thesis.pdf](thesis/paper/thesis.pdf)
- UT Austin tech report page: https://apps.cs.utexas.edu/apps/tech-reports/208015

The code and results for the thesis are in [thesis/](thesis/).

## Earlier 128-input Double DQN network

[sorting_network_128_1409_dqn.json](dqn-128-1409/sorting_network_128_1409_dqn.json) is a 128-input sorting network with 1409 comparators (depth 30). It starts from Van Voorhis's mesh construction, which gives 1411 comparators (1419 as tabulated in his 1971 report, less 8 from his 1974 refinement), and removes 2 more with DQN-guided local rewrites. Batcher's odd-even mergesort uses 1471. As far as we know, 1411 was the best previous figure.

[![128-wire sorting network with row sorters in blue, column sorters in orange, and cleanup in green](dqn-128-1409/sorting_network_128_1409_exact.png)](dqn-128-1409/sorting_network_128_1409_exact.png)

[Replay the checkpoint and verify the network on a CPU, or retrain on a GPU.](dqn-128-1409/README.md)
