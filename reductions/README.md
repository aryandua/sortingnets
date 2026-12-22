# A 302-comparator sorting network for 43 inputs

[The full circuit](Sort_43_302_19.json) sorts 43 inputs with **302 comparators in 19 layers**. It saves one comparison at the same depth as the [303-comparator entry in SorterHunter](https://github.com/bertdobbelaere/SorterHunter/blob/94a27c5c4a75c7719c2acb247e42fc91c3af6c56/Networks/Sorters/Sort_43_303_19.json). Justin Lyson’s [304-comparator circuit](https://github.com/bertdobbelaere/SorterHunter/blob/94a27c5c4a75c7719c2acb247e42fc91c3af6c56/Networks/Sorters/Sort_43_304_17.json) remains shallower at 17 layers. The minimum comparator count is open.

[![43-input circuit with the seven replacement comparators marked in orange](network-43.svg)](network-43.svg)

## Reproduce and verify

Run these commands from the repository root. The first two use only Python’s standard library.

```bash
python -m reductions.replay --search
python -m unittest reductions.test_replay
uv run merge58/verify_sat.py reductions/Sort_43_302_19.json
```

The first command rediscovers the seven replacement pairs, rebuilds the circuit, compares it to the saved list, and checks every reachable binary case. Omit `--search` for a faster replay of the saved rewrite. The last command checks the full list independently. CaDiCaL returns `UNSAT` when no binary input can produce an inversion.

## How the comparison was saved

Start with Bert Dobbelaere’s [44-input, 309-comparator sorter](https://github.com/bertdobbelaere/SorterHunter/blob/94a27c5c4a75c7719c2acb247e42fc91c3af6c56/Networks/Sorters/Sort_44_309_19.json), included with its [MIT license](upstream/LICENSE.SorterHunter). Fix input 16 to a value larger than every other input. Following this value to the last output removes five comparisons. Relabel the 43 surviving wires in order. Wires 15 and 42 now meet twice with neither touched in between. Removing the duplicate leaves 303 comparisons.

A CPU search over the final comparisons on the upper wires found a shorter circuit. Simplifying it gave the following changes. Positions are zero-based in the 303-gate circuit. All unlisted gates keep their relative order.

| Positions removed | New comparator pairs and insertion positions |
|---|---|
| 173, 193 | At 173, insert (41,42) and (38,41). |
| 219, 221, 232, 235, 247, 259 | At 219, insert (34,38). At 247, insert (36,37), (36,38), (37,39) and (39,40). |

The optional search fixes these edit sites and insertion counts. Within each row of the table it tries ordered, distinct pairs, allowing at most one new pair among the wires touched by the removed gates. It keeps failing examples to reject later candidates quickly. It stops at the first correct result of depth at most 19. This bounded search recovers the exact saved pairs. The rewrite depends on the surrounding circuit and uses no learned policy.

## Why the check is exhaustive

Before the first comparison between the middle 11 wires and the outer 32, the middle group maps its 2,048 binary inputs to 51 distinct patterns. The outer wires have five layers with strides 1, 2, 4, 8 and 16 in their own numbering. Each layer joins two independent blocks of equal size. If their patterns are `a` and `b`, the new halves are `a & b` and `a | b`. Starting with a single wire and iterating this rule gives 7,581 patterns on 32 wires.

The verifier reads the actual prefix, checks its structure, and runs the remaining gates on all **51 × 7,581 = 386,631** pattern pairs. The zero-one principle then gives correctness for all ordered inputs.
