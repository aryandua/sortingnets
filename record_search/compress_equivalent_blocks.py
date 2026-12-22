#!/usr/bin/env python3
"""Find exact shorter replacements for contiguous comparator blocks.

For each local wire count, a breadth-first search records one shortest
comparator sequence for every reachable Boolean function.  Contiguous blocks
in a corpus of valid sorting networks are then looked up by their exact truth
table.  Replacing a block by a shorter representative preserves the complete
network function, so every reported result is a smaller sorting network.
"""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

from verifier import (
    Comparator,
    apply_scalar,
    load_networks,
    score_bit_parallel,
    verify_scalar,
)

Behavior = Tuple[int, ...]
Network = Tuple[Comparator, ...]


def apply_comparator(value: int, comparator: Comparator) -> int:
    left, right = comparator
    if ((value >> left) & 1) == 0 and ((value >> right) & 1) == 1:
        return value ^ (1 << left) ^ (1 << right)
    return value


def append_comparator(
    behavior: Behavior, comparator: Comparator
) -> Behavior:
    return tuple(
        apply_comparator(value, comparator) for value in behavior
    )


def shortest_behaviors(
    wire_count: int, maximum_length: int
) -> Dict[Behavior, Network]:
    """Return one shortest sequence for every function reached by the bound."""

    pairs = tuple(itertools.combinations(range(wire_count), 2))
    identity = tuple(range(1 << wire_count))
    shortest: Dict[Behavior, Network] = {identity: ()}
    frontier = [identity]
    for _depth in range(1, maximum_length + 1):
        next_frontier: List[Behavior] = []
        for behavior in frontier:
            prefix = shortest[behavior]
            for comparator in pairs:
                extended = append_comparator(behavior, comparator)
                if extended in shortest:
                    continue
                shortest[extended] = prefix + (comparator,)
                next_frontier.append(extended)
        frontier = next_frontier
        if not frontier:
            break
    return shortest


def normalize_block(
    block: Sequence[Comparator],
) -> Tuple[List[int], Network]:
    wires = sorted({wire for comparator in block for wire in comparator})
    remap = {wire: index for index, wire in enumerate(wires)}
    normalized = tuple(
        (remap[left], remap[right]) for left, right in block
    )
    return wires, normalized


def instantiate(
    sequence: Iterable[Comparator], wires: Sequence[int]
) -> List[Comparator]:
    return [(wires[left], wires[right]) for left, right in sequence]


def block_behavior(
    wire_count: int, block: Sequence[Comparator]
) -> Behavior:
    return tuple(
        apply_scalar(value, block) for value in range(1 << wire_count)
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("networks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--max-wires", type=int, default=4)
    parser.add_argument("--max-block-length", type=int, default=8)
    parser.add_argument(
        "--minimum-block-length", type=int, default=2
    )
    args = parser.parse_args()

    if args.max_wires < 2:
        raise SystemExit("--max-wires must be at least two")
    if (
        args.minimum_block_length < 2
        or args.max_block_length < args.minimum_block_length
    ):
        raise SystemExit("invalid block-length interval")

    sources = load_networks(args.networks, args.n)
    for network in sources:
        if len(network) != args.length:
            raise RuntimeError("source has unexpected length")

    tables = {
        wire_count: shortest_behaviors(
            wire_count, args.max_block_length - 1
        )
        for wire_count in range(2, args.max_wires + 1)
    }
    print(
        "shortest behavior tables: {}".format(
            ", ".join(
                "{}w={}".format(wire_count, len(table))
                for wire_count, table in tables.items()
            )
        ),
        flush=True,
    )

    inspected = 0
    local_compressions = 0
    unique: Dict[Network, Dict[str, object]] = {}
    for source_index, network_list in enumerate(sources):
        network = tuple(network_list)
        for block_length in range(
            args.minimum_block_length, args.max_block_length + 1
        ):
            for position in range(len(network) - block_length + 1):
                block = network[position : position + block_length]
                wires, normalized = normalize_block(block)
                if len(wires) > args.max_wires:
                    continue
                inspected += 1
                replacement = tables[len(wires)].get(
                    block_behavior(len(wires), normalized)
                )
                if replacement is None or len(replacement) >= block_length:
                    continue
                local_compressions += 1
                candidate = (
                    network[:position]
                    + tuple(instantiate(replacement, wires))
                    + network[position + block_length :]
                )
                if candidate in unique:
                    continue
                score = score_bit_parallel(args.n, candidate)
                scalar = verify_scalar(args.n, candidate)
                if not score["valid"] or not scalar["valid"]:
                    raise RuntimeError(
                        "exact block replacement changed network behavior"
                    )
                unique[candidate] = {
                    "n": args.n,
                    "length": len(candidate),
                    "source": "exact shorter-block equivalence",
                    "source_network_index": source_index,
                    "block_start": position,
                    "original_block_length": block_length,
                    "replacement_block_length": len(replacement),
                    "block_wires": wires,
                    "actions": [list(comparator) for comparator in candidate],
                }

    output = sorted(
        unique.values(),
        key=lambda item: (
            item["length"],
            item["source_network_index"],
            item["block_start"],
            item["actions"],
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        "sources={} inspected_blocks={} compressible_blocks={} "
        "unique_smaller_networks={} output={}".format(
            len(sources),
            inspected,
            local_compressions,
            len(output),
            args.output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
