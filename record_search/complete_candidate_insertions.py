#!/usr/bin/env python3
"""Enumerate independently verified valid networks formed by one insertion."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

from verifier import (
    apply_scalar,
    is_sorted_value,
    load_networks,
    score_bit_parallel,
    verify_vectorized_inputs,
)

Comparator = Tuple[int, int]
Network = Tuple[Comparator, ...]


def network_sha256(network: Sequence[Comparator]) -> str:
    actions = [list(comparator) for comparator in network]
    encoded = json.dumps(actions, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def enumerate_positions(
    task: Tuple[
        int,
        int,
        Network,
        Tuple[int, ...],
        int,
        int,
        bool,
    ],
) -> Tuple[int, List[Dict[str, object]]]:
    (
        source_index,
        n,
        source,
        failing_inputs,
        position_begin,
        position_end,
        scalar_verification,
    ) = task
    comparators = [
        (left, right)
        for left in range(n)
        for right in range(left + 1, n)
    ]
    completions: List[Dict[str, object]] = []
    for position in range(position_begin, position_end):
        for comparator in comparators:
            candidate = (
                source[:position] + (comparator,) + source[position:]
            )
            if any(
                not is_sorted_value(apply_scalar(value, candidate))
                for value in failing_inputs
            ):
                continue
            if not score_bit_parallel(n, candidate)["valid"]:
                continue
            if scalar_verification:
                independent = verify_vectorized_inputs(n, candidate)
                if not independent["valid"]:
                    raise RuntimeError(
                        "bit-parallel/independent-input disagreement "
                        "on an insertion"
                    )
            completions.append(
                {
                    "n": n,
                    "length": len(candidate),
                    "source": (
                        "independently verified one-comparator completion"
                        if scalar_verification
                        else "bit-parallel-verified one-comparator completion"
                    ),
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


def enumerate_source(
    task: Tuple[int, int, Network],
) -> Tuple[int, List[Dict[str, object]]]:
    """Compatibility wrapper used by tests and single-source callers."""
    source_index, n, source = task
    score = score_bit_parallel(n, source)
    failing_inputs = failure_mask_values(score["failure_mask"])
    return enumerate_positions(
        (
            source_index,
            n,
            source,
            failing_inputs,
            0,
            len(source) + 1,
            True,
        )
    )


def failure_mask_values(mask: int) -> Tuple[int, ...]:
    values = []
    while mask:
        lowest = mask & -mask
        values.append(lowest.bit_length() - 1)
        mask ^= lowest
    return tuple(values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--skip-independent-verification",
        "--skip-scalar-verification",
        dest="skip_independent_verification",
        action="store_true",
        help=(
            "use only the exact bit-parallel verifier for generated "
            "parents; intended when a separate independent consumer revalidates "
            "the corpus"
        ),
    )
    args = parser.parse_args()

    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    sources = load_networks(args.candidates, args.n)
    if not sources:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text("[]\n")
        print(
            f"sources=0 valid_insertions=0 unique_networks=0 "
            f"output={args.output}"
        )
        return 0
    if any(len(network) != args.length for network in sources):
        raise SystemExit("candidate corpus has an unexpected length")
    tasks = []
    for index, network in enumerate(sources):
        source = tuple(network)
        score = score_bit_parallel(args.n, source)
        failing_inputs = failure_mask_values(score["failure_mask"])
        for position in range(len(source) + 1):
            tasks.append(
                (
                    index,
                    args.n,
                    source,
                    failing_inputs,
                    position,
                    position + 1,
                    not args.skip_independent_verification,
                )
            )

    pool = None
    if args.workers == 1:
        results = map(enumerate_positions, tasks)
    else:
        pool = multiprocessing.Pool(
            min(args.workers, len(tasks))
        )
        results = pool.imap_unordered(
            enumerate_positions, tasks, chunksize=1
        )

    unique: Dict[Network, Dict[str, object]] = {}
    total_completions = 0
    completions_by_source = [0] * len(sources)
    try:
        for source_index, completions in results:
            total_completions += len(completions)
            completions_by_source[source_index] += len(completions)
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

    for source_index, completion_count in enumerate(
        completions_by_source
    ):
        print(
            "source={} valid_insertions={}".format(
                source_index, completion_count
            ),
            flush=True,
        )

    output = sorted(
        unique.values(),
        key=lambda item: (
            item["source_network_index"],
            item["inserted_position"],
            item["inserted_comparator"],
        ),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, separators=(",", ":")) + "\n"
    )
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
