# sortingnets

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
