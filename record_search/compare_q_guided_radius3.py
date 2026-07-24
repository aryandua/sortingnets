#!/usr/bin/env python3
"""Count exact-neighborhood overlap between two Q-guided radius-three corpora.

GPU queue status totals also include the source baseline and, for the standard
one-generation runner, a final evolutionary batch.  This report deliberately
counts only the distinct exact three-position replacements described by the
action pools.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Dict, Set


def action_pools(template: dict) -> Dict[int, Set[int]]:
    pools = {}
    for item in template["q_action_pools"]:
        position = int(item["position"])
        actions = {int(action) for action in item["action_ids"]}
        actions.discard(int(item["original_action"]))
        if not actions:
            raise RuntimeError("action pool is empty")
        if position in pools:
            raise RuntimeError("duplicate action-pool position")
        pools[position] = actions
    return pools


def triple_count(pools: Dict[int, Set[int]]) -> int:
    return sum(
        len(pools[first]) * len(pools[second]) * len(pools[third])
        for first, second, third in combinations(sorted(pools), 3)
    )


def intersection_count(
    left: Dict[int, Set[int]],
    right: Dict[int, Set[int]],
) -> int:
    shared = {
        position: left[position] & right[position]
        for position in left.keys() & right.keys()
    }
    shared = {
        position: actions
        for position, actions in shared.items()
        if actions
    }
    return triple_count(shared)


def keyed_templates(path: Path) -> Dict[str, dict]:
    value = json.loads(path.read_text())
    if not isinstance(value, list) or not value:
        raise RuntimeError("{} is not a non-empty template list".format(path))
    keyed = {}
    for template in value:
        key = str(template["candidate_sha256"])
        if key in keyed:
            raise RuntimeError("{} contains a duplicate candidate".format(path))
        keyed[key] = template
    return keyed


def compare(left_path: Path, right_path: Path) -> dict:
    left = keyed_templates(left_path)
    right = keyed_templates(right_path)
    if left.keys() != right.keys():
        raise RuntimeError("template corpora cover different candidate sets")

    rows = []
    for candidate_sha256 in sorted(left):
        left_pools = action_pools(left[candidate_sha256])
        right_pools = action_pools(right[candidate_sha256])
        left_total = triple_count(left_pools)
        right_total = triple_count(right_pools)
        overlap = intersection_count(left_pools, right_pools)
        rows.append(
            {
                "candidate_sha256": candidate_sha256,
                "left_combinations": left_total,
                "right_combinations": right_total,
                "overlap_combinations": overlap,
                "left_only_combinations": left_total - overlap,
                "right_only_combinations": right_total - overlap,
                "union_combinations": left_total + right_total - overlap,
            }
        )

    totals = {
        key: sum(row[key] for row in rows)
        for key in (
            "left_combinations",
            "right_combinations",
            "overlap_combinations",
            "left_only_combinations",
            "right_only_combinations",
            "union_combinations",
        )
    }
    return {
        "left": str(left_path),
        "right": str(right_path),
        "templates": len(rows),
        **totals,
        "per_template": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    report = compare(args.left, args.right)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "templates={} left={} right={} overlap={} union={} "
        "right_only={} output={}".format(
            report["templates"],
            report["left_combinations"],
            report["right_combinations"],
            report["overlap_combinations"],
            report["union_combinations"],
            report["right_only_combinations"],
            args.output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
