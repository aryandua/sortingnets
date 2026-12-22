#!/usr/bin/env python3
"""Extract independently verified frontier genotypes absent from known corpora.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path

from verifier import (
    load_networks,
    score_bit_parallel,
    verify_vectorized_inputs,
)

Network = tuple[tuple[int, int], ...]


def score_network(task: tuple[int, Network]) -> tuple[Network, dict]:
    n, network = task
    return network, score_bit_parallel(n, network)


def independent_network(task: tuple[int, Network]) -> tuple[Network, dict]:
    n, network = task
    return network, verify_vectorized_inputs(n, network)


def mirror_network(n: int, network: Network) -> Network:
    return tuple(
        (n - 1 - right, n - 1 - left) for left, right in network
    )


def canonical_network(n: int, network: Network) -> Network:
    return min(network, mirror_network(n, network))


def network_sha256(network: Network) -> str:
    encoded = json.dumps(
        [list(comparator) for comparator in network],
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("frontiers", nargs="+", type=Path)
    parser.add_argument("--known", nargs="+", type=Path, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--failures", type=int, required=True)
    parser.add_argument(
        "--trusted-frontier-scores",
        action="store_true",
        help=(
            "prefilter by the frontier's declared failure count before "
            "independently rescoring retained candidates"
        ),
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel exact-scoring and independent-verification processes",
    )
    args = parser.parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be positive")

    known = set()
    for path in args.known:
        for loaded in load_networks(path, args.n):
            network = tuple(loaded)
            if len(network) != args.length:
                raise RuntimeError(f"{path} contains the wrong length")
            known.add(canonical_network(args.n, network))

    candidate_networks: set[Network] = set()
    for path in args.frontiers:
        data = json.loads(path.read_text())
        entries = data if isinstance(data, list) else [data]
        for entry in entries:
            if not isinstance(entry, dict) or "actions" not in entry:
                continue
            if (
                args.trusted_frontier_scores
                and "failing_input_count" in entry
                and int(entry["failing_input_count"]) != args.failures
            ):
                continue
            network = tuple(
                tuple(comparator) for comparator in entry["actions"]
            )
            if len(network) == args.length:
                candidate_networks.add(network)

    score_tasks = [
        (args.n, network) for network in candidate_networks
    ]
    if args.workers == 1:
        scored = [score_network(task) for task in score_tasks]
    else:
        with multiprocessing.Pool(args.workers) as pool:
            scored = list(
                pool.imap(score_network, score_tasks, chunksize=1)
            )

    selected: dict[Network, dict] = {}
    matching = 0
    considered = 0
    for network, score in scored:
        if score["failing_input_count"] != args.failures:
            continue
        considered += 1
        canonical = canonical_network(args.n, network)
        if canonical in known:
            matching += 1
            continue
        selected.setdefault(canonical, score)

    ordered = sorted(
        selected.items(),
        key=lambda item: (
            item[1]["failing_input_count"],
            item[1]["inversion_events"],
            item[0],
        ),
    )
    scalar_tasks = [(args.n, network) for network, _ in ordered]
    if args.workers == 1:
        independent_scored = [
            independent_network(task) for task in scalar_tasks
        ]
    else:
        with multiprocessing.Pool(args.workers) as pool:
            independent_scored = list(
                pool.imap(independent_network, scalar_tasks, chunksize=1)
            )
    independent_by_network = dict(independent_scored)
    output = []
    for network, score in ordered:
        independent = independent_by_network[network]
        if len(independent["failing_inputs"]) != args.failures:
            raise RuntimeError(
                "bit-parallel/independent verifier disagreement"
            )
        output.append(
            {
                "n": args.n,
                "length": args.length,
                "valid": False,
                "source": "novel independently verified Q frontier genotype",
                "candidate_sha256": network_sha256(network),
                "failing_inputs": independent["failing_inputs"],
                "inversion_events": score["inversion_events"],
                "actions": [
                    list(comparator) for comparator in network
                ],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        f"considered={considered} known_matches={matching} "
        f"novel_canonical_genotypes={len(output)} output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
