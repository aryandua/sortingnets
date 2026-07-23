#!/usr/bin/env python3
"""Enumerate scalar-verified valid networks formed by one insertion."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from verifier import load_networks, score_bit_parallel, verify_scalar

Comparator = Tuple[int, int]
Network = Tuple[Comparator, ...]


def network_sha256(network: Sequence[Comparator]) -> str:
    actions = [list(comparator) for comparator in network]
    encoded = json.dumps(actions, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def enumerate_source(
    task: Tuple[int, int, Network],
) -> Tuple[int, List[Dict[str, object]]]:
    source_index, n, source = task
    comparators = [
        (left, right)
        for left in range(n)
        for right in range(left + 1, n)
    ]
    completions: List[Dict[str, object]] = []
    for position in range(len(source) + 1):
        for comparator in comparators:
            candidate = (
                source[:position] + (comparator,) + source[position:]
            )
            if not score_bit_parallel(n, candidate)["valid"]:
                continue
            scalar = verify_scalar(n, candidate)
            if not scalar["valid"]:
                raise RuntimeError(
                    "bit-parallel/scalar disagreement on an insertion"
                )
            completions.append(
                {
                    "n": n,
                    "length": len(candidate),
                    "source": "scalar-verified one-comparator completion",
                    "source_network_index": source_index,
                    "source_candidate_sha256": network_sha256(source),
                    "inserted_position": position,
                    "inserted_comparator": list(comparator),
                    "candidate_sha256": network_sha256(candidate),
                    "actions": [
                        list(action) for action in candidate
                    ],
                }
            )
    return source_index, completions


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()

    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    sources = load_networks(args.candidates, args.n)
    if any(len(network) != args.length for network in sources):
        raise SystemExit("candidate corpus has an unexpected length")
    tasks = [
        (index, args.n, tuple(network))
        for index, network in enumerate(sources)
    ]

    pool = None
    if args.workers == 1:
        results = map(enumerate_source, tasks)
    else:
        pool = multiprocessing.Pool(
            min(args.workers, len(tasks))
        )
        results = pool.imap(enumerate_source, tasks)

    unique: Dict[Network, Dict[str, object]] = {}
    total_completions = 0
    try:
        for source_index, completions in results:
            total_completions += len(completions)
            print(
                "source={} valid_insertions={}".format(
                    source_index, len(completions)
                ),
                flush=True,
            )
            for completion in completions:
                network = tuple(
                    tuple(comparator)
                    for comparator in completion["actions"]
                )
                unique.setdefault(network, completion)
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    output = sorted(
        unique.values(),
        key=lambda item: (
            item["source_network_index"],
            item["inserted_position"],
            item["inserted_comparator"],
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        "sources={} valid_insertions={} unique_networks={} output={}".format(
            len(sources),
            total_completions,
            len(output),
            args.output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
