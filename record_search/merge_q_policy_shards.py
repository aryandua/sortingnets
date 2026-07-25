#!/usr/bin/env python3
"""Merge deterministic Q-policy sampling shards without rescoring them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def action_key(item: dict[str, Any]) -> tuple[tuple[int, int], ...]:
    return tuple(
        (int(comparator[0]), int(comparator[1]))
        for comparator in item["actions"]
    )


def read_list(path: Path) -> list[dict[str, Any]]:
    value = json.loads(path.read_text())
    if not isinstance(value, list):
        raise RuntimeError(f"{path} must contain a JSON list")
    return value


def write_json_atomic(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, separators=(",", ":")) + "\n"
    )
    temporary.replace(path)


def merge_frontiers(
    items: list[dict[str, Any]],
    per_mask: int,
    limit: int,
) -> tuple[list[dict[str, Any]], int]:
    frontier: dict[
        str,
        dict[
            tuple[tuple[int, int], ...],
            dict[str, Any],
        ],
    ] = {}
    for item in items:
        mask_key = item.get(
            "failure_mask_sha256",
            "candidate:" + item["candidate_sha256"],
        )
        genotype = action_key(item)
        bucket = frontier.setdefault(mask_key, {})
        old = bucket.get(genotype)
        objective = (
            int(item["failing_input_count"]),
            int(item["inversion_events"]),
            genotype,
        )
        if old is None:
            bucket[genotype] = item
        else:
            old_objective = (
                int(old["failing_input_count"]),
                int(old["inversion_events"]),
                action_key(old),
            )
            if objective < old_objective:
                bucket[genotype] = item
        if len(bucket) > per_mask:
            worst = max(
                bucket,
                key=lambda actions: (
                    int(bucket[actions]["failing_input_count"]),
                    int(bucket[actions]["inversion_events"]),
                    actions,
                ),
            )
            del bucket[worst]
    ordered = sorted(
        (
            item
            for bucket in frontier.values()
            for item in bucket.values()
        ),
        key=lambda item: (
            int(item["failing_input_count"]),
            int(item["inversion_events"]),
            action_key(item),
        ),
    )[:limit]
    return ordered, len(frontier)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("near_output", type=Path)
    parser.add_argument("frontier_output", type=Path)
    parser.add_argument(
        "--success-files", nargs="+", type=Path, required=True
    )
    parser.add_argument(
        "--near-files", nargs="+", type=Path, required=True
    )
    parser.add_argument(
        "--frontier-files", nargs="+", type=Path, required=True
    )
    parser.add_argument("--frontier-limit", type=int, default=32768)
    parser.add_argument("--frontier-per-mask", type=int, default=4)
    args = parser.parse_args()
    if args.frontier_limit < 1 or args.frontier_per_mask < 1:
        raise SystemExit(
            "--frontier-limit and --frontier-per-mask must be positive"
        )

    successes: dict[tuple[tuple[int, int], ...], dict[str, Any]] = {}
    for path in args.success_files:
        for item in read_list(path):
            successes.setdefault(action_key(item), item)
    ordered_successes = sorted(
        successes.values(),
        key=lambda item: (int(item["length"]), action_key(item)),
    )

    near_items = [
        json.loads(path.read_text()) for path in args.near_files
    ]
    if not all(isinstance(item, dict) for item in near_items):
        raise RuntimeError("near files must contain JSON objects")
    best_near = min(
        near_items,
        key=lambda item: (
            len(item["failing_inputs"]),
            int(item["inversion_events"]),
            action_key(item),
        ),
    )

    frontier_items = [
        item
        for path in args.frontier_files
        for item in read_list(path)
    ]
    ordered_frontier, frontier_masks = merge_frontiers(
        frontier_items,
        args.frontier_per_mask,
        args.frontier_limit,
    )

    write_json_atomic(args.output, ordered_successes)
    write_json_atomic(args.near_output, best_near)
    write_json_atomic(args.frontier_output, ordered_frontier)
    print(
        "shards={} successes={} frontier_masks={} frontier_candidates={} "
        "best_near=({}, {})".format(
            len(args.frontier_files),
            len(ordered_successes),
            frontier_masks,
            len(ordered_frontier),
            len(best_near["failing_inputs"]),
            best_near["inversion_events"],
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
