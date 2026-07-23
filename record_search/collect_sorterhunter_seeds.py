#!/usr/bin/env python3
"""Collect and verify size-51 networks printed by SorterHunter logs."""

from __future__ import annotations

import argparse
import ast
import json
import re
from pathlib import Path

from verifier import normalize_network, score_bit_parallel

NETWORK_PATTERN = re.compile(
    r"'N':14,'L':51,.*?'nw':(\[\(.*\)\])\}",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("logs", type=Path, nargs="+")
    args = parser.parse_args()

    networks = set()
    matches = 0
    for path in args.logs:
        for line in path.read_text(errors="replace").splitlines():
            match = NETWORK_PATTERN.search(line)
            if match is None:
                continue
            matches += 1
            parsed = ast.literal_eval(match.group(1))
            network = tuple(normalize_network(parsed, 14))
            if len(network) != 51:
                raise RuntimeError(
                    "{} yielded length {}".format(path, len(network))
                )
            networks.add(network)

    output = []
    for identifier, network in enumerate(sorted(networks), start=1):
        score = score_bit_parallel(14, network)
        if not score["valid"]:
            raise RuntimeError(
                "SorterHunter network {} failed verification".format(
                    identifier
                )
            )
        output.append(
            {
                "length": 51,
                "source": "SorterHunter hybrid walk",
                "id": identifier,
                "actions": [list(comparator) for comparator in network],
            }
        )

    if not output:
        raise SystemExit("no size-51 networks found")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        "matches={} unique={} verified={} output={}".format(
            matches, len(networks), len(output), args.output
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
