#!/usr/bin/env python3
"""Extract target-length basins from a parent-walk deletion checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
from typing import Dict, List, Tuple

from verifier import Comparator, score_bit_parallel, verify_scalar


def comparator_table(n: int) -> List[Comparator]:
    return [
        (left, right)
        for left in range(n)
        for right in range(left + 1, n)
    ]


def verify_checkpoint_network(
    task: tuple[int, int, int, List[Comparator]],
) -> tuple[int, int, List[Comparator], dict, dict]:
    n, stored_failures, stored_inversions, network = task
    score = score_bit_parallel(n, network)
    if (
        score["failing_input_count"] != stored_failures
        or score["inversion_events"] != stored_inversions
    ):
        raise RuntimeError("checkpoint score does not verify")
    scalar = verify_scalar(n, network)
    if len(scalar["failing_inputs"]) != stored_failures:
        raise RuntimeError("bit-parallel/scalar verifier disagreement")
    return stored_failures, stored_inversions, network, score, scalar


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--parent-length", type=int, required=True)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel exact-verification processes",
    )
    args = parser.parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be positive")

    lines = args.checkpoint.read_text().splitlines()
    if len(lines) < 4 or lines[0] != "SORTINGNETS_CHECKPOINT_V3":
        raise SystemExit("only checkpoint V3 is supported")
    generation = int(lines[1])
    population_size = int(lines[3])
    if len(lines) != population_size + 4:
        raise SystemExit("checkpoint population is truncated")

    comparators = comparator_table(args.n)
    identity_id = len(comparators)
    checkpoint_sha256 = hashlib.sha256(
        args.checkpoint.read_bytes()
    ).hexdigest()
    parsed = []
    for line_number, line in enumerate(lines[4:], start=5):
        fields = [int(field) for field in line.split()]
        if len(fields) != 7 + args.parent_length:
            raise SystemExit(
                "line {} has the wrong field count".format(line_number)
            )
        identifiers = fields[7:]
        if identifiers.count(identity_id) != 1:
            raise SystemExit(
                "line {} does not encode exactly one deletion".format(
                    line_number
                )
            )
        if any(
            identifier < 0 or identifier > identity_id
            for identifier in identifiers
        ):
            raise SystemExit(
                "line {} has an invalid comparator id".format(
                    line_number
                )
            )
        network = [
            comparators[identifier]
            for identifier in identifiers
            if identifier != identity_id
        ]
        parsed.append((fields[0], fields[1], network))

    minimum_failures = min(item[0] for item in parsed)
    tasks = [
        (args.n, stored_failures, stored_inversions, network)
        for stored_failures, stored_inversions, network in parsed
        if stored_failures == minimum_failures
    ]
    if args.workers == 1:
        verified = [verify_checkpoint_network(task) for task in tasks]
    else:
        with multiprocessing.Pool(args.workers) as pool:
            verified = list(
                pool.imap(
                    verify_checkpoint_network,
                    tasks,
                    chunksize=1,
                )
            )
    representatives: Dict[
        int, Tuple[int, List[Comparator], dict, dict]
    ] = {}
    for (
        _,
        stored_inversions,
        network,
        score,
        scalar,
    ) in verified:
        old = representatives.get(score["failure_mask"])
        if old is None or stored_inversions < old[0]:
            representatives[score["failure_mask"]] = (
                stored_inversions,
                network,
                score,
                scalar,
            )

    output = []
    for basin_id, failure_mask in enumerate(sorted(representatives)):
        inversions, network, _, scalar = representatives[failure_mask]
        actions = [list(comparator) for comparator in network]
        canonical = json.dumps(actions, separators=(",", ":")).encode()
        output.append(
            {
                "n": args.n,
                "length": args.parent_length - 1,
                "valid": scalar["valid"],
                "source": "GPU valid-parent walk deletion frontier",
                "checkpoint_sha256": checkpoint_sha256,
                "checkpoint_generation": generation,
                "basin_id": basin_id,
                "candidate_sha256": hashlib.sha256(
                    canonical
                ).hexdigest(),
                "failing_inputs": scalar["failing_inputs"],
                "inversion_events": inversions,
                "actions": actions,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output, separators=(",", ":")) + "\n"
    )
    print(
        "population={} minimum_failures={} basins={} output={}".format(
            population_size,
            minimum_failures,
            len(output),
            args.output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
