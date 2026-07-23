#!/usr/bin/env python3
"""Convert a V3 GPU checkpoint population to verified candidate JSON."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
from typing import Sequence

from verifier import score_bit_parallel, verify_scalar

Comparator = tuple[int, int]
Network = tuple[Comparator, ...]


def comparator_table(n: int) -> list[Comparator]:
    return [
        (left, right)
        for left in range(n)
        for right in range(left + 1, n)
    ]


def network_sha256(network: Sequence[Comparator]) -> str:
    encoded = json.dumps(
        [list(comparator) for comparator in network],
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def scalar_score(task: tuple[int, Network]) -> tuple[Network, dict]:
    n, network = task
    return network, verify_scalar(n, network)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument(
        "--stored-length",
        type=int,
        help="comparator slots stored per checkpoint candidate",
    )
    parser.add_argument(
        "--drop-identity",
        action="store_true",
        help="remove action id C(n,2), used for parent-walk deletions",
    )
    parser.add_argument("--max-failures", type=int)
    parser.add_argument("--scalar-workers", type=int, default=1)
    args = parser.parse_args()
    if args.scalar_workers < 1:
        raise SystemExit("--scalar-workers must be positive")
    stored_length = args.stored_length or args.length

    lines = args.checkpoint.read_text().splitlines()
    if len(lines) < 4 or lines[0] != "SORTINGNETS_CHECKPOINT_V3":
        raise RuntimeError("expected a V3 GPU checkpoint")
    generation = int(lines[1])
    count = int(lines[3])
    if len(lines) != count + 4:
        raise RuntimeError("checkpoint population count does not match")

    comparators = comparator_table(args.n)
    parsed: list[tuple[Network, tuple[int, int]]] = []
    for index, line in enumerate(lines[4:]):
        fields = [int(value) for value in line.split()]
        if len(fields) != 7 + stored_length:
            raise RuntimeError(
                f"checkpoint candidate {index} has the wrong field count"
            )
        stored_objective = (fields[0], fields[1])
        action_ids = fields[7:]
        maximum_action = (
            len(comparators)
            if args.drop_identity
            else len(comparators) - 1
        )
        if any(action < 0 or action > maximum_action for action in action_ids):
            raise RuntimeError(
                f"checkpoint candidate {index} has an invalid action"
            )
        identity_count = sum(
            action == len(comparators) for action in action_ids
        )
        if args.drop_identity and identity_count != (
            stored_length - args.length
        ):
            raise RuntimeError(
                f"checkpoint candidate {index} has the wrong identity count"
            )
        network = tuple(
            comparators[action]
            for action in action_ids
            if action < len(comparators)
        )
        if len(network) != args.length:
            raise RuntimeError(
                f"checkpoint candidate {index} has the wrong output length"
            )
        score = score_bit_parallel(args.n, network)
        objective = (
            score["failing_input_count"],
            score["inversion_events"],
        )
        if objective != stored_objective:
            raise RuntimeError(
                f"checkpoint candidate {index} score disagrees"
            )
        if (
            args.max_failures is None
            or objective[0] <= args.max_failures
        ):
            parsed.append((network, objective))

    tasks = [(args.n, network) for network, _ in parsed]
    if args.scalar_workers == 1:
        scalar_results = [scalar_score(task) for task in tasks]
    else:
        with multiprocessing.Pool(args.scalar_workers) as pool:
            scalar_results = list(
                pool.imap(scalar_score, tasks, chunksize=1)
            )
    scalar_by_network = dict(scalar_results)

    output = []
    for network, objective in sorted(
        parsed, key=lambda item: (item[1], item[0])
    ):
        scalar = scalar_by_network[network]
        if scalar["failing_input_count"] != objective[0]:
            raise RuntimeError(
                "bit-parallel and scalar checkpoint scores disagree"
            )
        output.append(
            {
                "n": args.n,
                "length": args.length,
                "valid": objective[0] == 0,
                "source": "verified GPU V3 checkpoint candidate",
                "checkpoint_generation": generation,
                "candidate_sha256": network_sha256(network),
                "failing_inputs": scalar["failing_inputs"],
                "inversion_events": objective[1],
                "actions": [
                    list(comparator) for comparator in network
                ],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        f"generation={generation} checkpoint_candidates={count} "
        f"retained={len(output)} scalar_verified={len(output)} "
        f"output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
