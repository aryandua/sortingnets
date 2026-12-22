#!/usr/bin/env python3
"""Build deduplicated fixed-prefix, symbolic-suffix SAT templates."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from verifier import load_networks, score_bit_parallel


def network_sha256(network: tuple[tuple[int, int], ...]) -> str:
    encoded = json.dumps(
        [list(comparator) for comparator in network],
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("frontier", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--target-length", type=int, required=True)
    parser.add_argument("--cuts", required=True)
    parser.add_argument(
        "--expected-failures",
        type=int,
        help="reject source networks with a different exact failure count",
    )
    args = parser.parse_args()

    cuts = sorted(
        {int(value) for value in args.cuts.split(",")}, reverse=True
    )
    if not cuts or cuts[0] >= args.target_length or cuts[-1] < 0:
        raise SystemExit("cuts must lie in [0, target-length)")

    networks: list[tuple[tuple[int, int], ...]] = []
    for loaded in load_networks(args.frontier, args.n):
        network = tuple(loaded)
        if len(network) != args.target_length:
            raise RuntimeError(
                f"source network has length {len(network)}, "
                f"expected {args.target_length}"
            )
        score = score_bit_parallel(args.n, network)
        if score["valid"]:
            raise RuntimeError("frontier contains a valid sorting network")
        if (
            args.expected_failures is not None
            and score["failing_input_count"] != args.expected_failures
        ):
            raise RuntimeError(
                "source network has "
                f"{score['failing_input_count']} failing inputs, "
                f"expected {args.expected_failures}"
            )
        networks.append(network)
    networks = sorted(set(networks))

    # Different record-length trajectories frequently converge before their
    # final few actions.  SAT only depends on the fixed prefix, so merge those
    # duplicates and retain every source hash as provenance.
    prefix_sources: dict[
        tuple[int, tuple[tuple[int, int], ...]], set[str]
    ] = defaultdict(set)
    for network in networks:
        source_hash = network_sha256(network)
        for cut in cuts:
            prefix_sources[(cut, network[:cut])].add(source_hash)

    dummy = (0, args.n - 1)
    output = []
    ordered = sorted(
        prefix_sources.items(),
        key=lambda item: (-item[0][0], item[0][1]),
    )
    for (cut, prefix), source_hashes in ordered:
        actions = list(prefix) + [dummy] * (
            args.target_length - cut
        )
        mutable_positions = list(range(cut, args.target_length))
        score = score_bit_parallel(args.n, actions)
        output.append(
            {
                "n": args.n,
                "length": args.target_length,
                "valid": score["valid"],
                "source": "Q-frontier symbolic suffix completion",
                "template_id": len(output),
                "source_candidate_sha256s": sorted(source_hashes),
                "prefix_length": cut,
                "mutable_positions": mutable_positions,
                "initial_failing_input_count": score[
                    "failing_input_count"
                ],
                "initial_inversion_events": score["inversion_events"],
                "actions": [
                    list(comparator) for comparator in actions
                ],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    by_cut = {
        cut: sum(candidate["prefix_length"] == cut for candidate in output)
        for cut in cuts
    }
    print(
        f"networks={len(networks)} cuts={cuts} templates={len(output)} "
        f"by_cut={by_cut} output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
