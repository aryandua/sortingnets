#!/usr/bin/env python3
"""Rank comparator positions for targeted exact radius-three search."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from verifier import load_networks, score_bit_parallel, verify_scalar


def network_sha256(network: list[tuple[int, int]]) -> str:
    encoded = json.dumps(
        [list(comparator) for comparator in network],
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def append_unique(
    selected: list[int], positions: list[int], limit: int
) -> None:
    for position in positions:
        if position not in selected:
            selected.append(position)
        if len(selected) >= limit:
            return


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--network-index", type=int, default=0)
    parser.add_argument("--window-size", type=int, default=10)
    args = parser.parse_args()

    networks = list(load_networks(args.candidates, args.n))
    if args.network_index < 0 or args.network_index >= len(networks):
        raise SystemExit("--network-index is out of range")
    network = list(networks[args.network_index])
    baseline = score_bit_parallel(args.n, network)
    if baseline["valid"]:
        raise RuntimeError("mutation analysis expects an incomplete network")
    scalar = verify_scalar(args.n, network)
    if scalar["failing_input_count"] != baseline["failing_input_count"]:
        raise RuntimeError("independent verifiers disagree")

    comparators = [
        (left, right)
        for left in range(args.n)
        for right in range(left + 1, args.n)
    ]
    state_dtype = np.uint16 if args.n <= 15 else np.uint32
    all_values = np.arange(1 << args.n, dtype=state_dtype)
    failing_values = np.asarray(
        scalar["failing_inputs"], dtype=state_dtype
    )
    all_swap_counts = []
    failing_swap_counts = []
    for left, right in network:
        all_swap = (
            ((all_values >> left) & 1) == 0
        ) & (((all_values >> right) & 1) == 1)
        failing_swap = (
            ((failing_values >> left) & 1) == 0
        ) & (((failing_values >> right) & 1) == 1)
        all_swap_counts.append(int(all_swap.sum()))
        failing_swap_counts.append(int(failing_swap.sum()))
        all_values[all_swap] ^= (1 << left) | (1 << right)
        failing_values[failing_swap] ^= (1 << left) | (1 << right)

    rows = []
    for position, original in enumerate(network):
        deleted = network[:position] + network[position + 1 :]
        deletion = score_bit_parallel(args.n, deleted)
        best_objective: tuple[int, int] | None = None
        best_replacements = []
        for replacement in comparators:
            if replacement == original:
                continue
            candidate = list(network)
            candidate[position] = replacement
            score = score_bit_parallel(args.n, candidate)
            objective = (
                score["failing_input_count"],
                score["inversion_events"],
            )
            if best_objective is None or objective < best_objective:
                best_objective = objective
                best_replacements = [replacement]
            elif objective == best_objective:
                best_replacements.append(replacement)
        rows.append(
            {
                "position": position,
                "comparator": list(original),
                "failing_input_swaps": failing_swap_counts[position],
                "all_input_swaps": all_swap_counts[position],
                "deletion_failing_inputs": deletion[
                    "failing_input_count"
                ],
                "deletion_inversion_events": deletion[
                    "inversion_events"
                ],
                "best_replacement_failing_inputs": best_objective[0],
                "best_replacement_inversion_events": best_objective[1],
                "best_replacements": [
                    list(comparator)
                    for comparator in best_replacements
                ],
            }
        )

    replacement_order = sorted(
        rows,
        key=lambda row: (
            row["best_replacement_failing_inputs"],
            row["best_replacement_inversion_events"],
            row["deletion_failing_inputs"],
            row["deletion_inversion_events"],
            row["position"],
        ),
    )
    deletion_order = sorted(
        rows,
        key=lambda row: (
            row["deletion_failing_inputs"],
            row["deletion_inversion_events"],
            row["best_replacement_failing_inputs"],
            row["best_replacement_inversion_events"],
            row["position"],
        ),
    )
    active_order = sorted(
        (
            row
            for row in rows
            if row["failing_input_swaps"] > 0
        ),
        key=lambda row: (
            -row["failing_input_swaps"],
            -row["position"],
        ),
    )

    active_positions = [
        row["position"] for row in active_order[: args.window_size]
    ]
    mixed_positions: list[int] = []
    quarter = max(1, args.window_size // 4)
    append_unique(
        mixed_positions,
        [row["position"] for row in replacement_order[:quarter]],
        args.window_size,
    )
    append_unique(
        mixed_positions,
        [row["position"] for row in deletion_order[:quarter]],
        args.window_size,
    )
    append_unique(
        mixed_positions,
        [row["position"] for row in active_order],
        args.window_size,
    )
    append_unique(
        mixed_positions,
        [row["position"] for row in replacement_order],
        args.window_size,
    )

    output = {
        "n": args.n,
        "length": len(network),
        "network_index": args.network_index,
        "candidate_sha256": network_sha256(network),
        "baseline_failing_inputs": baseline["failing_input_count"],
        "baseline_inversion_events": baseline["inversion_events"],
        "scalar_failing_inputs": scalar["failing_inputs"],
        "window_size": args.window_size,
        "recommended_failure_active_positions": sorted(
            active_positions
        ),
        "recommended_mixed_positions": sorted(mixed_positions),
        "positions": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        "candidate={} baseline=({},{}) active={} mixed={} output={}".format(
            output["candidate_sha256"],
            baseline["failing_input_count"],
            baseline["inversion_events"],
            output["recommended_failure_active_positions"],
            output["recommended_mixed_positions"],
            args.output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
