#!/usr/bin/env python3
"""Merge deterministic Q-policy sampling shards without rescoring them."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable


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
    items: Iterable[dict[str, Any]],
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
    seen_masks: set[str] = set()
    retained = 0
    global_cutoff: (
        tuple[int, int, tuple[tuple[int, int], ...]] | None
    ) = None

    def prune_global() -> tuple[
        int,
        tuple[int, int, tuple[tuple[int, int], ...]],
    ]:
        ranked = sorted(
            (
                (
                    int(item["failing_input_count"]),
                    int(item["inversion_events"]),
                    genotype,
                    mask_key,
                )
                for mask_key, bucket in frontier.items()
                for genotype, item in bucket.items()
            )
        )
        keep = {
            (mask_key, genotype)
            for _failures, _inversions, genotype, mask_key
            in ranked[:limit]
        }
        for mask_key in list(frontier):
            bucket = frontier[mask_key]
            for genotype in list(bucket):
                if (mask_key, genotype) not in keep:
                    del bucket[genotype]
            if not bucket:
                del frontier[mask_key]
        worst = ranked[min(limit, len(ranked)) - 1]
        return len(keep), worst[:3]

    for item in items:
        mask_key = item.get(
            "failure_mask_sha256",
            "candidate:" + item["candidate_sha256"],
        )
        seen_masks.add(mask_key)
        scalar_objective = (
            int(item["failing_input_count"]),
            int(item["inversion_events"]),
        )
        # Most large n=17 shard entries are already strictly worse than the
        # mature global frontier. Avoid materializing a 70-comparator tuple
        # unless the scalar objective can still cross the exact cutoff.
        if (
            global_cutoff is not None
            and scalar_objective > global_cutoff[:2]
        ):
            continue
        genotype = action_key(item)
        objective = scalar_objective + (genotype,)
        if global_cutoff is not None and objective >= global_cutoff:
            continue
        bucket = frontier.setdefault(mask_key, {})
        old = bucket.get(genotype)
        if old is None:
            bucket[genotype] = item
            retained += 1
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
            retained -= 1
        if retained > 2 * limit:
            retained, global_cutoff = prune_global()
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
    return ordered, len(seen_masks)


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

    frontier_items = (
        item
        for path in args.frontier_files
        for item in read_list(path)
    )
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
