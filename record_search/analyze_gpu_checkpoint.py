#!/usr/bin/env python3
"""Extract exact failure-mask representatives from a GPU V3 checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, List, Tuple

from verifier import Comparator, score_bit_parallel, verify_scalar


def comparator_table(n: int) -> List[Comparator]:
    return [
        (left, right)
        for left in range(n)
        for right in range(left + 1, n)
    ]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    args = parser.parse_args()

    lines = args.checkpoint.read_text().splitlines()
    if len(lines) < 4 or lines[0] != "SORTINGNETS_CHECKPOINT_V3":
        raise SystemExit("only checkpoint V3 is supported")
    generation = int(lines[1])
    population_size = int(lines[3])
    checkpoint_sha256 = hashlib.sha256(
        args.checkpoint.read_bytes()
    ).hexdigest()
    if len(lines) != population_size + 4:
        raise SystemExit("checkpoint population is truncated")

    comparators = comparator_table(args.n)
    parsed = []
    for line_number, line in enumerate(lines[4:], start=5):
        fields = [int(field) for field in line.split()]
        if len(fields) != 7 + args.length:
            raise SystemExit(
                "line {} has the wrong field count".format(line_number)
            )
        network = [comparators[identifier] for identifier in fields[7:]]
        parsed.append((fields[0], fields[1], network))

    minimum_failures = min(item[0] for item in parsed)
    representatives: Dict[int, Tuple[int, List[Comparator], dict]] = {}
    for stored_failures, stored_inversions, network in parsed:
        if stored_failures != minimum_failures:
            continue
        score = score_bit_parallel(args.n, network)
        if (
            score["failing_input_count"] != stored_failures
            or score["inversion_events"] != stored_inversions
        ):
            raise RuntimeError("checkpoint score does not verify")
        old = representatives.get(score["failure_mask"])
        if old is None or stored_inversions < old[0]:
            representatives[score["failure_mask"]] = (
                stored_inversions,
                network,
                score,
            )

    output = []
    for basin_id, failure_mask in enumerate(sorted(representatives)):
        inversions, network, _ = representatives[failure_mask]
        scalar = verify_scalar(args.n, network)
        actions = [list(comparator) for comparator in network]
        canonical = json.dumps(actions, separators=(",", ":")).encode()
        output.append(
            {
                "n": args.n,
                "length": args.length,
                "valid": False,
                "source": "GPU V3 checkpoint population",
                "checkpoint_sha256": checkpoint_sha256,
                "checkpoint_generation": generation,
                "basin_id": basin_id,
                "candidate_sha256": hashlib.sha256(canonical).hexdigest(),
                "failing_inputs": scalar["failing_inputs"],
                "inversion_events": inversions,
                "actions": actions,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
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
