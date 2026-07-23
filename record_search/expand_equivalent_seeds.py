#!/usr/bin/env python3
"""Expand valid corpora with exact short-block comparator identities."""

from __future__ import annotations

import argparse
import itertools
import json
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from verifier import Comparator, apply_scalar, load_networks, score_bit_parallel

Network = Tuple[Comparator, ...]


@lru_cache(maxsize=None)
def identity_groups(
    wire_count: int, block_length: int
) -> Dict[Network, Tuple[Network, ...]]:
    pairs = tuple(itertools.combinations(range(wire_count), 2))
    by_behavior: Dict[Tuple[int, ...], List[Network]] = {}
    for sequence in itertools.product(pairs, repeat=block_length):
        behavior = tuple(
            apply_scalar(value, sequence)
            for value in range(1 << wire_count)
        )
        by_behavior.setdefault(behavior, []).append(sequence)

    result: Dict[Network, Tuple[Network, ...]] = {}
    for sequences in by_behavior.values():
        if len(sequences) < 2:
            continue
        alternatives = tuple(sequences)
        for sequence in sequences:
            result[sequence] = alternatives
    return result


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
    sequence: Sequence[Comparator], wires: Sequence[int]
) -> List[Comparator]:
    return [(wires[left], wires[right]) for left, right in sequence]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("networks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--max-wires", type=int, default=4)
    parser.add_argument("--max-block-length", type=int, default=4)
    parser.add_argument(
        "--max-alternatives-per-block",
        type=int,
        default=0,
        help="zero keeps every exact alternative",
    )
    parser.add_argument(
        "--max-new-per-source",
        type=int,
        default=0,
        help="zero keeps every generated rewrite",
    )
    args = parser.parse_args()

    if args.max_wires < 2 or args.max_block_length < 2:
        raise SystemExit("identity bounds must be at least two")
    sources = load_networks(args.networks, args.n)
    expanded = {tuple(network) for network in sources}
    rewritten_blocks = 0
    rewrites = 0
    for network in sources:
        if len(network) != args.length:
            raise RuntimeError("source has unexpected length")
        source_rewrites = 0
        limit_reached = False
        for block_length in range(2, args.max_block_length + 1):
            for position in range(len(network) - block_length + 1):
                block = network[position : position + block_length]
                wires, normalized = normalize_block(block)
                if len(wires) > args.max_wires:
                    continue
                alternatives = identity_groups(
                    len(wires), block_length
                ).get(normalized, ())
                if not alternatives:
                    continue
                rewritten_blocks += 1
                if args.max_alternatives_per_block:
                    alternatives = alternatives[
                        : args.max_alternatives_per_block
                    ]
                for alternative in alternatives:
                    candidate = list(network)
                    candidate[
                        position : position + block_length
                    ] = instantiate(alternative, wires)
                    before = len(expanded)
                    expanded.add(tuple(candidate))
                    added = len(expanded) != before
                    rewrites += added
                    source_rewrites += added
                    if (
                        args.max_new_per_source
                        and source_rewrites >= args.max_new_per_source
                    ):
                        limit_reached = True
                        break
                if limit_reached:
                    break
            if limit_reached:
                break

    output = []
    for identifier, network in enumerate(sorted(expanded), start=1):
        score = score_bit_parallel(args.n, network)
        if not score["valid"]:
            raise RuntimeError(
                "equivalent rewrite {} is invalid".format(identifier)
            )
        output.append(
            {
                "n": args.n,
                "length": args.length,
                "source": "exact short-block identity expansion",
                "id": identifier,
                "actions": [list(comparator) for comparator in network],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        "sources={} rewritten_blocks={} new_rewrites={} unique={} "
        "verified={} output={}".format(
            len(sources),
            rewritten_blocks,
            rewrites,
            len(expanded),
            len(output),
            args.output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
