#!/usr/bin/env python3
"""Build fixed-prefix, symbolic-suffix n=15 record templates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from verifier import load_networks, score_bit_parallel


def network_sha256(network: list[tuple[int, int]]) -> str:
    encoded = json.dumps(
        [list(comparator) for comparator in network],
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("parents", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--parent-length", type=int, required=True)
    parser.add_argument("--target-length", type=int, required=True)
    parser.add_argument("--cuts", required=True)
    args = parser.parse_args()

    cuts = sorted(
        {int(value) for value in args.cuts.split(",")}, reverse=True
    )
    if not cuts or cuts[0] >= args.target_length or cuts[-1] < 0:
        raise SystemExit("cuts must lie in [0, target_length)")
    parents = []
    for loaded in load_networks(args.parents, args.n):
        parent = list(loaded)
        if len(parent) != args.parent_length:
            raise RuntimeError("parent has the wrong length")
        if not score_bit_parallel(args.n, parent)["valid"]:
            raise RuntimeError("parent is not a sorting network")
        parents.append(parent)
    parents = sorted(set(tuple(parent) for parent in parents))

    dummy = (0, args.n - 1)
    output = []
    for parent_index, parent_tuple in enumerate(parents):
        parent = list(parent_tuple)
        parent_hash = network_sha256(parent)
        for cut in cuts:
            actions = parent[:cut] + [dummy] * (
                args.target_length - cut
            )
            mutable_positions = list(
                range(cut, args.target_length)
            )
            score = score_bit_parallel(args.n, actions)
            output.append(
                {
                    "n": args.n,
                    "length": args.target_length,
                    "valid": score["valid"],
                    "source": "verified parent symbolic suffix completion",
                    "template_id": len(output),
                    "parent_index": parent_index,
                    "parent_candidate_sha256": parent_hash,
                    "prefix_length": cut,
                    "mutable_positions": mutable_positions,
                    "initial_failing_input_count": score[
                        "failing_input_count"
                    ],
                    "initial_inversion_events": score[
                        "inversion_events"
                    ],
                    "actions": [
                        list(comparator) for comparator in actions
                    ],
                }
            )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        f"parents={len(parents)} cuts={cuts} templates={len(output)} "
        f"output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
