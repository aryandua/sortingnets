#!/usr/bin/env python3
"""Merge, deduplicate, and independently score near-network corpora."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
from typing import Sequence, Tuple

from verifier import load_networks, score_bit_parallel, verify_scalar

Comparator = Tuple[int, int]
Network = Tuple[Comparator, ...]


def candidate_sha256(network: Sequence[Comparator]) -> str:
    actions = [list(comparator) for comparator in network]
    encoded = json.dumps(actions, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def mask_values(mask: int):
    values = []
    while mask:
        lowest = mask & -mask
        values.append(lowest.bit_length() - 1)
        mask ^= lowest
    return values


def score_network(
    task: tuple[int, Network],
) -> tuple[Network, dict, dict]:
    n, network = task
    return (
        network,
        score_bit_parallel(n, network),
        verify_scalar(n, network),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--max-failures", type=int, default=3)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel scalar-verification processes",
    )
    args = parser.parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be positive")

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

    tasks = [(args.n, network) for network in networks]
    if args.workers == 1:
        checked = [score_network(task) for task in tasks]
    else:
        with multiprocessing.Pool(args.workers) as pool:
            checked = list(
                pool.imap(score_network, tasks, chunksize=1)
            )

    scored = []
    for network, bit_parallel, scalar in checked:
        if (
            bit_parallel["valid"] != scalar["valid"]
            or bit_parallel["failing_input_count"]
            != scalar["failing_input_count"]
        ):
            raise RuntimeError(
                "bit-parallel/scalar disagreement while merging"
            )
        if bit_parallel["failing_input_count"] > args.max_failures:
            raise RuntimeError(
                "candidate exceeds --max-failures"
            )
        scored.append((network, bit_parallel))

    scored.sort(
        key=lambda item: (
            item[1]["failing_input_count"],
            item[1]["inversion_events"],
            item[0],
        )
    )
    output = []
    for identifier, (network, score) in enumerate(scored, start=1):
        output.append(
            {
                "n": args.n,
                "length": args.length,
                "valid": score["valid"],
                "source": "deduplicated exact-scored candidate corpus",
                "id": identifier,
                "candidate_sha256": candidate_sha256(network),
                "failing_inputs": mask_values(score["failure_mask"]),
                "inversion_events": score["inversion_events"],
                "actions": [
                    list(comparator) for comparator in network
                ],
            }
        )

    if not output:
        raise SystemExit("no candidates loaded")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        "loaded={} unique={} scalar_verified={} output={}".format(
            loaded, len(output), len(output), args.output
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
