#!/usr/bin/env python3
"""Project valid sorting networks by removing either outer wire."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Sequence, Tuple

from verifier import Comparator, load_networks, score_bit_parallel


def project_outer_wire(
    network: Sequence[Comparator], removed: int
) -> Tuple[Comparator, ...]:
    projected: List[Comparator] = []
    for left, right in network:
        if left == removed or right == removed:
            continue
        projected.append(
            (
                left - int(left > removed),
                right - int(right > removed),
            )
        )
    return tuple(projected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--source-n", type=int, required=True)
    parser.add_argument("--target-length", type=int, required=True)
    args = parser.parse_args()

    if args.source_n < 2:
        raise SystemExit("--source-n must be at least two")
    target_n = args.source_n - 1
    sources = []
    for path in args.inputs:
        sources.extend(load_networks(path, args.source_n))

    projected = set()
    for source_index, network in enumerate(sources):
        source_score = score_bit_parallel(args.source_n, network)
        if not source_score["valid"]:
            raise RuntimeError(
                "source network {} is not valid".format(source_index)
            )
        for removed in (0, args.source_n - 1):
            candidate = project_outer_wire(network, removed)
            if len(candidate) == args.target_length:
                projected.add(candidate)

    output = []
    for identifier, network in enumerate(sorted(projected), start=1):
        score = score_bit_parallel(target_n, network)
        if not score["valid"]:
            raise RuntimeError(
                "projected network {} is not valid".format(identifier)
            )
        output.append(
            {
                "n": target_n,
                "length": args.target_length,
                "source": "valid n={} outer-wire projection".format(
                    args.source_n
                ),
                "id": identifier,
                "actions": [list(comparator) for comparator in network],
            }
        )

    if not output:
        raise SystemExit(
            "no size-{} projections found".format(args.target_length)
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        "sources={} projected={} verified={} output={}".format(
            len(sources), len(projected), len(output), args.output
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
