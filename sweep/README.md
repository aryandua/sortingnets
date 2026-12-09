# Uniform local search over 32 to 64 inputs

Across 33 starting circuits, **all 11,711 single-gate deletions and 21,595 two-to-one bypasses failed**. Each failure had a binary input that the edited circuit left unsorted. [The CSV](results.csv) lists the number of sites tried on each circuit. This is a negative control for the search methods. It leaves other starting circuits, larger rewrites and optimality open.

## Run the control

Use a local clone of [SorterHunter](https://github.com/bertdobbelaere/SorterHunter) containing revision [94a27c5](https://github.com/bertdobbelaere/SorterHunter/tree/94a27c5c4a75c7719c2acb247e42fc91c3af6c56/Networks/Sorters). From this repository’s root, substitute your clone’s path in the command below.

```bash
uv run --python 3.12 --with python-sat==1.9.dev26 python -m sweep.run /path/to/SorterHunter > sweep.csv
diff -u sweep/results.csv sweep.csv
uv run --python 3.12 --with python-sat==1.9.dev26 python -m unittest sweep.test_run
```

Add `--width 43` to the first command for a single width. The scanner reads the pinned Git objects directly, so the clone’s current branch and uncommitted edits are irrelevant.

## What was tested

Each width uses the smallest sorter in the pinned collection, breaking ties by lowest depth. At 58 inputs we use the previously published [463-comparator sorter](../merge58/Sort_58_463_21.json). At 43 inputs we start from the 303-comparator entry. The [302-comparator result](../reductions/README.md) uses a different starting circuit and a larger rewrite. The CSV includes a SHA-256 digest of every seed.

For each gate, try deleting it. For each pair of gates sharing a wire that can be brought together by commuting disjoint gates, also try replacing both with a single comparison of the two unshared wires. For instance, replacing `(0,1), (1,2)` with `(0,2)` bypasses wire 1. Keeping either original gate instead is already covered by the deletion tests. The CSV counts edit sites, which need not produce distinct circuits. Successful sites, if any, are indexed from zero in the original gate list.

The [independent solver](../merge58/verify_sat.py) first checks each seed. A fast filter tests each candidate on contiguous runs of ones, their complements and previously found failing inputs. Every survivor goes to the solver. A counterexample must fail on direct replay. If no counterexample exists, the candidate sorts by the zero-one principle. There is no depth cap. As a positive control, the tests recover a five-comparator sorter from a six-comparator circuit on four inputs for which all six single deletions fail.
