# Sorting 58 inputs with 463 comparisons in 21 layers

The [complete network](Sort_58_463_21.json) improves the smallest entry in
[Bert Dobbelaere’s December 8, 2026 table](https://github.com/bertdobbelaere/SorterHunter/blob/94a27c5c4a75c7719c2acb247e42fc91c3af6c56/sorting_networks_extended.html)
by one comparison at the same depth. This establishes $S(58) \le 463$.
The minimum size remains open. The table also contains larger networks at 19 and 20 layers.

| Construction | Group sorters | Merge | Total | Depth |
|---|---:|---:|---:|---:|
| [Brian Pursley](https://doi.org/10.5281/zenodo.24453126) | 210 | 254 | 464 | 21 |
| First shorter merge | 210 | 253 | 463 | 22 |
| Archived network | 210 | 253 | 463 | 21 |

[![58-input sorting network. Teal marks the four group sorters and orange marks the merge.](network-58.svg)](network-58.svg)

## Reproduce

Run these commands from the repository root. The first two require only
Python 3.9 or later. The third independently checks the complete circuit
with CaDiCaL using uv and Python 3.10 or later. The fourth uses GCC or
Clang with C++17 support to rerun the search and compare the resulting
**ordered list of 463 comparators** with the archive.

```sh
python3 -m merge58.reproduce
python3 -m unittest merge58.test_reproduce
uv run merge58/verify_sat.py merge58/Sort_58_463_21.json
python3 -m merge58.reproduce --search
```

The archived JSON has SHA-256
`0cd917cf33286f0b0620e34bd537d2bd2f8c865954e74f5e8aaa0495b0ff3b61`.
Its first 210 comparisons sort the four groups in order. Each pair
`[i,j]` sends the minimum to zero-based wire `i` and the maximum to
`j`. Gates on disjoint wires can run concurrently. Assigning each gate
one layer after the later of its two predecessors gives depth 21.

## Why the check is exhaustive

1. The Python checker partitions the first 210 gates into runs of 60, 60,
   45 and 45. It checks that each run stays inside its own group and sorts
   every binary input on that group. The wire ranges are 0–15, 16–31,
   32–44 and 45–57.
2. Each sorted binary group is characterized by its number of zeros.
   Enumerating all four counts gives $17^2 \cdot 14^2 = 56{,}644$ possible
   inputs to the 253-gate merge. The checker applies AND and OR to bit-packed
   inputs and checks every adjacent output for an inversion. Every gate
   conserves the number of ones, so ordered output is sufficient.
3. If an output on arbitrary ordered keys had an inversion, thresholding
   between the two inverted values would give a binary inversion.
   Thresholding commutes with minimum and maximum. This proves correctness
   for all inputs.

The SAT checker makes no assumptions about the four groups. It encodes the
comparators directly and asks whether any of the $2^{58}$ binary inputs
produces an adjacent inversion. The result is UNSAT.

## Search

The search builds on the thesis’s representation of a partial circuit by
its reachable binary outputs. This experiment uses enumerative local search
and simulated annealing. It uses no learned policy or training data.
OpenAI Codex assisted with the search, verification and implementation.

At the start of each epoch, the search freezes part of the merge and
deduplicates the binary words reaching that point. It moves gates past
disjoint gates to isolate a region on four wires. A breadth-first search
supplies short replacement circuits and all 24 permutations of their output
wires. A permutation can be propagated through later gates by relabeling
their wires. The implementation requires the original wire order at the end.

For a given four-bit input, at most six local outputs have the same number
of ones. Testing those outputs in the remainder of the circuit quickly
rules out replacements. Every surviving edit is checked on the full set of
words at the frozen boundary. Gates that never swap can then be removed.

The first pass used seed 1658 and a score targeting 466 gates at depth 20.
It found a 253-gate merge at epoch 167, iteration 439. Pairing it with the
smallest group sorters gave 463 gates at depth 22. The second pass used
seed 2158 and a depth target of 21 at size 463. It succeeded at epoch 0,
iteration 210. Both 13-wire sorters are reflected by mapping each gate
$(i,j)$ to $(12-j,12-i)$. All indices in the search log start at zero.

## Sources

- [Jannik Wiest](https://doi.org/10.5281/zenodo.24442070) reported a
  464-comparator network at depth 24 using groups of sizes 10, 16, 16 and 16.
- The starting circuit is [Brian Pursley’s 464-comparator, depth-21 network](https://github.com/brianpursley/sorting-networks/blob/2f78062b7aaab03e98d42c3788ca2301fce8eaf4/networks/Sort_58_464_21.json).
  The archived result modifies its merge and uses reflected group sorters.
  See [Pursley’s MIT license](upstream/LICENSE.Pursley) and
  [component credits](https://github.com/brianpursley/sorting-networks/blob/2f78062b7aaab03e98d42c3788ca2301fce8eaf4/THIRD_PARTY_NOTICES.md).
- The five unmodified comparator lists in [upstream](upstream/) come
  from [SorterHunter at revision 94a27c5](https://github.com/bertdobbelaere/SorterHunter/tree/94a27c5c4a75c7719c2acb247e42fc91c3af6c56/Networks/Sorters).
  See [Bert Dobbelaere’s MIT license](upstream/LICENSE.SorterHunter).
