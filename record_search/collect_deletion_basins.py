#!/usr/bin/env python3
"""Collect distinct best defect basins from all one-comparator deletions."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Dict, Optional, Tuple

from verifier import load_networks, score_bit_parallel, verify_scalar


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parents", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--target-length", type=int, required=True)
    args = parser.parse_args()

    best: Optional[Tuple[int, int]] = None
    representatives: Dict[int, Tuple[int, int, list]] = {}
    evaluated = 0
    for parent_index, parent in enumerate(
        load_networks(args.parents, args.n)
    ):
        if len(parent) != args.target_length + 1:
            raise RuntimeError(
                "parent {} has length {}".format(
                    parent_index, len(parent)
                )
            )
        for deleted_position in range(len(parent)):
            candidate = (
                parent[:deleted_position] + parent[deleted_position + 1 :]
            )
            score = score_bit_parallel(args.n, candidate)
            key = (
                score["failing_input_count"],
                score["inversion_events"],
            )
            evaluated += 1
            if best is None or key < best:
                best = key
                representatives.clear()
            if key == best:
                representatives.setdefault(
                    score["failure_mask"],
                    (parent_index, deleted_position, candidate),
                )

    output = []
    for basin_id, failure_mask in enumerate(sorted(representatives)):
        parent_index, deleted_position, candidate = representatives[
            failure_mask
        ]
        scalar = verify_scalar(args.n, candidate)
        if scalar["failing_input_count"] != best[0]:
            raise RuntimeError(
                "scalar verifier disagrees for basin {}".format(basin_id)
            )
        actions = [list(comparator) for comparator in candidate]
        canonical = json.dumps(actions, separators=(",", ":")).encode()
        output.append(
            {
                "n": args.n,
                "length": args.target_length,
                "valid": False,
                "source": "best valid-parent deletion basin",
                "basin_id": basin_id,
                "parent_index": parent_index,
                "deleted_position": deleted_position,
                "candidate_sha256": hashlib.sha256(canonical).hexdigest(),
                "failing_inputs": scalar["failing_inputs"],
                "inversion_events": best[1],
                "actions": actions,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        "evaluated={} best={} basins={} output={}".format(
            evaluated, best, len(output), args.output
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
