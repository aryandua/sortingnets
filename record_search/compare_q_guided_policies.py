#!/usr/bin/env python3
"""Count an exact union across two or more Q-guided action-pool corpora."""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path
from typing import Dict, Sequence, Set

from compare_q_guided_radius3 import (
    action_pools,
    combination_count,
    keyed_templates,
)


def intersect_pools(
    policies: Sequence[Dict[int, Set[int]]],
) -> Dict[int, Set[int]]:
    if not policies:
        raise ValueError("at least one policy pool is required")
    shared_positions = set(policies[0])
    for policy in policies[1:]:
        shared_positions.intersection_update(policy)
    shared = {}
    for position in shared_positions:
        actions = set(policies[0][position])
        for policy in policies[1:]:
            actions.intersection_update(policy[position])
        if actions:
            shared[position] = actions
    return shared


def subset_key(indices: Sequence[int]) -> str:
    return "&".join(str(index) for index in indices)


def compare_policies(paths: Sequence[Path], radius: int) -> dict:
    if len(paths) < 2:
        raise ValueError("at least two policy corpora are required")
    corpora = [keyed_templates(path) for path in paths]
    candidate_keys = corpora[0].keys()
    if any(corpus.keys() != candidate_keys for corpus in corpora[1:]):
        raise RuntimeError("template corpora cover different candidate sets")

    subset_indices = [
        indices
        for size in range(1, len(paths) + 1)
        for indices in combinations(range(len(paths)), size)
    ]
    totals = {subset_key(indices): 0 for indices in subset_indices}
    rows = []
    for candidate_sha256 in sorted(candidate_keys):
        pools = [
            action_pools(corpus[candidate_sha256])
            for corpus in corpora
        ]
        intersections = {}
        union = 0
        for indices in subset_indices:
            count = combination_count(
                intersect_pools([pools[index] for index in indices]),
                radius,
            )
            key = subset_key(indices)
            intersections[key] = count
            totals[key] += count
            union += count if len(indices) % 2 else -count
        rows.append(
            {
                "candidate_sha256": candidate_sha256,
                "intersections": intersections,
                "union_combinations": union,
            }
        )

    union_total = sum(
        count if key.count("&") % 2 == 0 else -count
        for key, count in totals.items()
    )
    return {
        "radius": radius,
        "templates": len(rows),
        "policies": [str(path) for path in paths],
        "intersection_combinations": totals,
        "union_combinations": union_total,
        "per_template": rows,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("radius", type=int)
    parser.add_argument("output", type=Path)
    parser.add_argument("policies", nargs="+", type=Path)
    args = parser.parse_args()

    report = compare_policies(args.policies, args.radius)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "radius={} policies={} templates={} union={} output={}".format(
            report["radius"],
            len(report["policies"]),
            report["templates"],
            report["union_combinations"],
            args.output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
