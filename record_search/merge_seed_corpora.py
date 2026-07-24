#!/usr/bin/env python3
"""Merge, deduplicate, and independently verify sorting-network corpora."""

from __future__ import annotations

import argparse
import json
import multiprocessing
from pathlib import Path

from verifier import load_networks, score_bit_parallel


def verify_network(
    task: tuple[int, tuple[tuple[int, int], ...]],
) -> tuple[tuple[int, int], ...]:
    n, network = task
    if not score_bit_parallel(n, network)["valid"]:
        raise RuntimeError("merged network is not valid")
    return network


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", type=Path, nargs="+")
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel exact-verification processes",
    )
    parser.add_argument(
        "--trusted-verified-inputs",
        action="store_true",
        help=(
            "deduplicate without repeating exact verification when every "
            "input corpus was already independently verified"
        ),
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

    if not networks:
        raise SystemExit("no networks loaded")

    ordered = sorted(networks)
    if args.trusted_verified_inputs:
        verified = ordered
    else:
        tasks = [(args.n, network) for network in ordered]
        if args.workers == 1:
            verified = [verify_network(task) for task in tasks]
        else:
            with multiprocessing.Pool(
                min(args.workers, len(tasks))
            ) as pool:
                verified = list(
                    pool.imap(verify_network, tasks, chunksize=1)
                )

    output = []
    for identifier, network in enumerate(verified, start=1):
        output.append(
            {
                "n": args.n,
                "length": args.length,
                "source": "deduplicated multilevel seed corpus",
                "id": identifier,
                "actions": [list(comparator) for comparator in network],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, separators=(",", ":")) + "\n"
    )
    print(
        "loaded={} unique={} verified={} trusted_inputs={} output={}".format(
            loaded,
            len(networks),
            len(output),
            args.trusted_verified_inputs,
            args.output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
