#!/usr/bin/env python3
"""Merge, deduplicate, and independently verify sorting-network corpora."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from verifier import load_networks, score_bit_parallel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    args = parser.parse_args()

    networks = set()
    loaded = 0
    for path in args.inputs:
        for network in load_networks(path, args.n):
            loaded += 1
            if len(network) != args.length:
                raise RuntimeError(
                    "{} contains a length-{} network".format(
                        path, len(network)
                    )
                )
            networks.add(tuple(network))

    output = []
    for identifier, network in enumerate(sorted(networks), start=1):
        score = score_bit_parallel(args.n, network)
        if not score["valid"]:
            raise RuntimeError(
                "merged network {} is not valid".format(identifier)
            )
        output.append(
            {
                "n": args.n,
                "length": args.length,
                "source": "deduplicated multilevel seed corpus",
                "id": identifier,
                "actions": [list(comparator) for comparator in network],
            }
        )

    if not output:
        raise SystemExit("no networks loaded")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        "loaded={} unique={} verified={} output={}".format(
            loaded, len(networks), len(output), args.output
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
