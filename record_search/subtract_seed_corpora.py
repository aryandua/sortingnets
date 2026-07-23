#!/usr/bin/env python3
"""Write the verified networks in one corpus that are absent from others."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from verifier import load_networks, score_bit_parallel


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("excluded", nargs="+", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    args = parser.parse_args()

    excluded = {
        tuple(network)
        for path in args.excluded
        for network in load_networks(path, args.n)
    }
    retained = sorted(
        {
            tuple(network)
            for network in load_networks(args.candidates, args.n)
            if tuple(network) not in excluded
        }
    )

    output = []
    for identifier, network in enumerate(retained, start=1):
        if len(network) != args.length:
            raise RuntimeError("candidate has unexpected length")
        score = score_bit_parallel(args.n, network)
        if not score["valid"]:
            raise RuntimeError("candidate is not a sorting network")
        output.append(
            {
                "n": args.n,
                "length": args.length,
                "source": "verified corpus set difference",
                "id": identifier,
                "actions": [
                    list(comparator) for comparator in network
                ],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        "candidates={} excluded={} retained={} verified={} output={}".format(
            len(load_networks(args.candidates, args.n)),
            len(excluded),
            len(retained),
            len(output),
            args.output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
