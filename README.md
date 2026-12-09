# sortingnets

## 58-input sorting network

The [complete circuit](merge58/Sort_58_463_21.json) sorts 58 inputs with **463 comparators in 21 layers**. It saves one comparison at the same depth as [Brian Pursley’s 464-comparator network](https://github.com/bertdobbelaere/SorterHunter/blob/94a27c5c4a75c7719c2acb247e42fc91c3af6c56/Networks/Sorters/Sort_58_464_21.json). The four group sorters use 210 comparisons and the merge uses 253.

[![58-input network with four group sorters in teal and the merge in orange](merge58/network-58.svg)](merge58/network-58.svg)

[Reproduce the CPU search and verify the circuit](merge58/README.md). The search uses four-wire rewrites and simulated annealing. The result establishes an upper bound of 463. The minimum remains open.

## Thesis

**Autonomous Discovery of Sorting Networks with Deep Reinforcement Learning**
Aryan Dua, Turing Scholars honors thesis, University of Texas at Austin, December 2025 (HR-25-35).

- PDF: [thesis/paper/thesis.pdf](thesis/paper/thesis.pdf)
- UT Austin tech report page: https://apps.cs.utexas.edu/apps/tech-reports/208015

The code and results for the thesis are in [thesis/](thesis/).

## 128-input network

[sorting_network_128_1409_dqn.json](dqn-128-1409/sorting_network_128_1409_dqn.json) is a 128-input sorting network with 1409 comparators (depth 30). It starts from Van Voorhis's mesh construction, which gives 1411 comparators (1419 as tabulated in his 1971 report, less 8 from his 1974 refinement), and removes 2 more with DQN-guided local rewrites. Batcher's odd-even mergesort uses 1471. As far as we know, 1411 was the best previous figure.

[![128-wire sorting network with row sorters in blue, column sorters in orange, and cleanup in green](dqn-128-1409/sorting_network_128_1409_exact.png)](dqn-128-1409/sorting_network_128_1409_exact.png)

[Replay the checkpoint and verify the network on a CPU, or retrain on a GPU.](dqn-128-1409/README.md)
