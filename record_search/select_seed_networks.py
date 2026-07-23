#!/usr/bin/env python3
"""Select indexed networks from a corpus and independently verify them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from verifier import load_networks, score_bit_parallel, verify_scalar


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("networks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument(
        "--indices",
        required=True,
        help="comma-separated zero-based source indices",
    )
    args = parser.parse_args()

    try:
        indices = [int(field) for field in args.indices.split(",")]
    except ValueError as error:
        raise SystemExit("--indices must contain integers") from error
    if not indices or len(indices) != len(set(indices)) or min(indices) < 0:
        raise SystemExit("--indices are empty, negative, or duplicated")

    sources = load_networks(args.networks, args.n)
    if max(indices) >= len(sources):
        raise SystemExit("--indices select beyond the source corpus")

    output = []
    for identifier, source_index in enumerate(indices, start=1):
        network = sources[source_index]
        if len(network) != args.length:
            raise RuntimeError("selected network has unexpected length")
        if (
            not score_bit_parallel(args.n, network)["valid"]
            or not verify_scalar(args.n, network)["valid"]
        ):
            raise RuntimeError("selected network is not valid")
        output.append(
            {
                "n": args.n,
                "length": args.length,
                "source": "indexed verified corpus selection",
                "source_network_index": source_index,
                "id": identifier,
                "actions": [
                    list(comparator) for comparator in network
                ],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        "sources={} selected={} verified={} output={}".format(
            len(sources), len(indices), len(output), args.output
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
