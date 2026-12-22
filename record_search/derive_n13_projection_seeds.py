#!/usr/bin/env python3
"""Derive diverse size-45 n=13 seeds from valid n=14 networks.

Removing outer wire 0 or 13 preserves sorting and can leave networks of
different sizes. This script exhaustively removes enough comparators from
45--48-comparator projections to reach size 45, scores the resulting networks,
and retains the best distinct candidates. The retained networks need not
already sort: gpu_search_n13 deletes one more comparator and searches the
resulting size-44 neighborhoods.
"""

from __future__ import annotations

import argparse
import heapq
import itertools
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

Comparator = Tuple[int, int]
Network = Tuple[Comparator, ...]


def popcount(value: int) -> int:
    bit_count = getattr(int, "bit_count", None)
    if bit_count is not None:
        return value.bit_count()
    return bin(value).count("1")


def make_scorer(n: int):
    input_count = 1 << n
    mask = (1 << input_count) - 1
    initial = []
    for wire in range(n):
        bits = 0
        for value in range(input_count):
            if (value >> wire) & 1:
                bits |= 1 << value
        initial.append(bits)

    def score(network: Sequence[Comparator]) -> Tuple[int, int]:
        wires = initial[:]
        for left, right in network:
            old_left = wires[left]
            old_right = wires[right]
            wires[left] = old_left | old_right
            wires[right] = old_left & old_right
        failure_mask = 0
        inversions = 0
        for left in range(n - 1):
            failure_mask |= ((~wires[left]) & mask) & wires[left + 1]
            for right in range(left + 1, n):
                inversions += popcount(
                    ((~wires[left]) & mask) & wires[right]
                )
        return popcount(failure_mask), inversions

    return score


def project_outer_wires(networks: Sequence[Dict]) -> List[Network]:
    projected = set()
    for item in networks:
        for removed in (0, 13):
            network = []
            for left, right in item["actions"]:
                if left == removed or right == removed:
                    continue
                network.append(
                    (
                        left - int(left > removed),
                        right - int(right > removed),
                    )
                )
            if 45 <= len(network) <= 48:
                projected.add(tuple(network))
    return sorted(projected)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("networks", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--keep", type=int, default=100)
    args = parser.parse_args()

    networks = json.loads(args.networks.read_text())
    projected = project_outer_wires(networks)
    score = make_scorer(13)

    # Heap keys are negated so the worst retained item is at index zero.
    retained = []
    seen = set()
    for projection_index, network in enumerate(projected):
        projection_score = score(network)
        if projection_score[0] != 0:
            raise RuntimeError(
                "outer-wire projection {} is not valid".format(
                    projection_index
                )
            )
        deletion_count = len(network) - 45
        for deleted in itertools.combinations(
            range(len(network)), deletion_count
        ):
            deleted_set = set(deleted)
            candidate = tuple(
                comparator
                for position, comparator in enumerate(network)
                if position not in deleted_set
            )
            if candidate in seen:
                continue
            seen.add(candidate)
            failures, inversions = score(candidate)
            rank = (
                -failures,
                -inversions,
                -projection_index,
                tuple(-position for position in deleted),
            )
            record = (
                rank,
                failures,
                inversions,
                projection_index,
                len(network),
                deleted,
                candidate,
            )
            if len(retained) < args.keep:
                heapq.heappush(retained, record)
            elif rank > retained[0][0]:
                heapq.heapreplace(retained, record)

    retained.sort(key=lambda item: (item[1], item[2], item[3:6]))
    output = []
    for (
        _,
        failures,
        inversions,
        projection_index,
        projection_length,
        deleted,
        candidate,
    ) in retained:
        output.append(
            {
                "n": 13,
                "length": 45,
                "source": "n14 outer-wire projection",
                "projection_index": projection_index,
                "projection_length": projection_length,
                "deleted_positions": list(deleted),
                "failing_input_count": failures,
                "inversion_events": inversions,
                "actions": [list(comparator) for comparator in candidate],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        "projected={} candidates={} retained={} best=({}, {})".format(
            len(projected),
            len(seen),
            len(output),
            output[0]["failing_input_count"],
            output[0]["inversion_events"],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
