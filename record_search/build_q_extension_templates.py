#!/usr/bin/env python3
"""Embed Q-generated sorters into symbolic one-wire extension templates."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Sequence, Tuple

from verifier import load_networks, score_bit_parallel, verify_scalar

Comparator = Tuple[int, int]


def network_sha256(network: Sequence[Comparator]) -> str:
    encoded = json.dumps(
        [list(comparator) for comparator in network],
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def layer_boundaries(network: Sequence[Comparator]) -> list[int]:
    boundaries = [0]
    used = set()
    for position, comparator in enumerate(network):
        if used.intersection(comparator):
            boundaries.append(position)
            used.clear()
        used.update(comparator)
    boundaries.append(len(network))
    return sorted(set(boundaries))


def quantile_boundaries(values: Sequence[int], count: int) -> list[int]:
    if count == 1:
        return [values[len(values) // 2]]
    return [
        values[round(index * (len(values) - 1) / (count - 1))]
        for index in range(count)
    ]


def insert_template(
    source: Sequence[Comparator],
    boundaries: Sequence[int],
    dummy: Comparator,
) -> tuple[list[Comparator], list[int]]:
    grouped = {}
    for boundary in sorted(boundaries):
        grouped[boundary] = grouped.get(boundary, 0) + 1
    output = []
    mutable_positions = []
    for source_position in range(len(source) + 1):
        for _ in range(grouped.get(source_position, 0)):
            mutable_positions.append(len(output))
            output.append(dummy)
        if source_position < len(source):
            output.append(source[source_position])
    return output, mutable_positions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-n", type=int, required=True)
    parser.add_argument("--source-length", type=int, required=True)
    parser.add_argument("--extra-comparators", type=int, required=True)
    parser.add_argument("--source-count", type=int, default=8)
    parser.add_argument("--source-start", type=int, default=0)
    parser.add_argument("--random-patterns", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260723)
    args = parser.parse_args()
    if args.source_start < 0 or args.source_count < 1:
        raise SystemExit(
            "--source-start must be nonnegative and --source-count positive"
        )

    target_n = args.source_n + 1
    sources = []
    for network in load_networks(args.sources, args.source_n):
        source = tuple(network)
        if len(source) != args.source_length:
            raise RuntimeError("source has unexpected length")
        if not score_bit_parallel(args.source_n, source)["valid"]:
            raise RuntimeError("source is not valid")
        if not verify_scalar(args.source_n, source)["valid"]:
            raise RuntimeError("source fails scalar verification")
        sources.append(source)
    sources = sorted(set(sources))
    sources = sources[
        args.source_start : args.source_start + args.source_count
    ]

    rng = random.Random(args.seed)
    output = []
    seen = set()
    dummy = (0, target_n - 1)
    for source_index, source in enumerate(sources):
        layers = layer_boundaries(source)
        patterns = [
            quantile_boundaries(
                list(range(len(source) + 1)),
                args.extra_comparators,
            ),
            quantile_boundaries(layers, args.extra_comparators),
            [
                round(
                    (index + 0.5)
                    * len(source)
                    / args.extra_comparators
                )
                for index in range(args.extra_comparators)
            ],
        ]
        for _ in range(args.random_patterns):
            patterns.append(
                sorted(
                    rng.randrange(len(source) + 1)
                    for _ in range(args.extra_comparators)
                )
            )
        for boundaries in patterns:
            actions, mutable_positions = insert_template(
                source, boundaries, dummy
            )
            key = (tuple(actions), tuple(mutable_positions))
            if key in seen:
                continue
            seen.add(key)
            initial_score = score_bit_parallel(target_n, actions)
            output.append(
                {
                    "n": target_n,
                    "length": len(actions),
                    "valid": initial_score["valid"],
                    "source": "Q-network symbolic one-wire extension",
                    "template_id": len(output),
                    "source_index": args.source_start + source_index,
                    "source_candidate_sha256": network_sha256(source),
                    "insertion_boundaries": list(boundaries),
                    "mutable_positions": mutable_positions,
                    "initial_failing_input_count": initial_score[
                        "failing_input_count"
                    ],
                    "initial_inversion_events": initial_score[
                        "inversion_events"
                    ],
                    "actions": [
                        list(comparator) for comparator in actions
                    ],
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        "sources={} templates={} target=n{}/{} output={}".format(
            len(sources),
            len(output),
            target_n,
            args.source_length + args.extra_comparators,
            args.output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
