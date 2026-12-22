# Sorting 59 inputs with 475 comparators

The [full sorting network](Sort_59_475_23.json) uses **475 comparators in 23 layers**. This saves one comparison and adds three layers relative to [the smallest 59-wire entry in Dobbelaere’s December 8, 2026 table](https://github.com/bertdobbelaere/SorterHunter/blob/94a27c5c4a75c7719c2acb247e42fc91c3af6c56/Networks/Sorters/Sort_59_476_20.json). It gives the upper bound $S(59) \le 475$. The minimum remains open.

## Verify and replay

From the repository root, run

```sh
python3 -m merge59.reproduce
python3 -m unittest merge59.test_reproduce
uv run merge58/verify_sat.py merge59/Sort_59_475_23.json
python3 -m merge59.reproduce --search
```

The first two commands use Python 3.9+ and the standard library. The third checks the entire list with CaDiCaL using uv and Python 3.10+. The last compiles the [local search](search.cpp) with GCC or Clang supporting C++17. It starts with two small four-way merge circuits and reproduces all 475 comparators in order. SHA-256 of the archived JSON is `98e18b214507556a290a58eb8ea8a64b4753caa766da25d290d4ef248b17a004`.

## Where the savings come from

Four sorters of widths 11, 16, 16 and 16 use $35+3(60)=215$ comparisons. To merge their outputs, take the even and odd entries of each group separately, numbering from zero. This yields two four-way merge problems of widths 30 and 29. In each, repeat the same split to obtain 14- and 15-wire building blocks.

| Stage | Comparators | Calculation |
|---|---:|---|
| Merge the four even streams of lengths 6, 8, 8, 8 | 105 | $39+39+27$ |
| Merge the four odd streams of lengths 5, 8, 8, 8 | 100 | $39+35+27-1$ |
| Interleave and merge the two streams | 57 | $28+29$ |
| Shorten each end of the combined circuit | −2 | $65\to64$ and $71\to70$ |
| **Complete merge** | **260** | **$105+100+57-2$** |

In each split, the even stream has between zero and four more zeros than the odd stream. Compare odd-stream entry $i$ to even-stream entry $i+d$ for gaps $d=2,1$, ignoring out-of-range pairs. A zero-count difference $t>d$ becomes $2d-t$. Both streams stay sorted and their final difference is at most one. A relabeling puts the comparators into ascending order.

The [search driver](reproduce.py) reduces the 29-wire merge from 101 to 100 in 274,603 proposals using seed 1. It extracts terminal comparisons by commuting disjoint pairs, then searches the two ends with seed 7 for 137 and 10 proposals. Each end uses a 30-wire projection. The low-end comparisons avoid wire 29, so the rewrites are disjoint. The [four-wire search](../merge58/search.h) considers output permutations and checks every surviving edit against the whole reachable set. This experiment uses simulated annealing without a learned policy.

## Correctness

The independent structured verifier reads the saved list, validates the wire numbers and recomputes the depth. It tests the four group sorters on every binary input of their respective widths. A sorted binary group is determined by its zero count. The remaining 260 comparisons sort all $12\times17^3=58{,}956$ combinations. By the zero–one principle, the circuit sorts arbitrary ordered values. The separate SAT check returned `UNSAT` for the existence of an adjacent inversion on any binary input.

## Sources

- The [11-input sorter](data/Sort_11_35_8.json) and [16-input sorter](../merge58/upstream/Sort_16_60_10.json) come from [Bert Dobbelaere’s collection](https://github.com/bertdobbelaere/SorterHunter/tree/94a27c5c4a75c7719c2acb247e42fc91c3af6c56/Networks/Sorters). See [the MIT license](../merge58/upstream/LICENSE.SorterHunter).
- The [15-wire](data/15.json) and [14-wire](data/14.json) seeds start from a 41-comparator merger of four sorted groups of four. It uses four 5-comparator row sorters and the 21-gate finite instance of [SortForge’s periodic four-way merger](https://github.com/totomanov/sortforge/blob/fc10aaa2f7b085752e1228138afa93e6a6c226a5/src/forge/periodic.rs#L73-L77). Fixing one or two high values in the first sorted group and pruning gives 39 and 36 gates respectively. A preliminary local search shortened the latter to 35. Both saved seeds are checked exhaustively during replay. See [SortForge’s MIT license](../mesh/data/upstream/LICENSE.sortforge).
