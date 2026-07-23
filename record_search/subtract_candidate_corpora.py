#!/usr/bin/env python3
"""Write independently verified near networks absent from other corpora."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence, Tuple

from merge_candidate_corpora import candidate_sha256, mask_values
from verifier import load_networks, score_bit_parallel, verify_scalar

Comparator = Tuple[int, int]
Network = Tuple[Comparator, ...]


def mirror_network(n: int, network: Sequence[Comparator]) -> Network:
    return tuple((n - 1 - right, n - 1 - left) for left, right in network)


def network_key(
    n: int, network: Sequence[Comparator], mirror_canonical: bool
) -> Network:
    original = tuple(network)
    if not mirror_canonical:
        return original
    return min(original, mirror_network(n, original))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("excluded", nargs="+", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--max-failures", type=int, default=3)
    parser.add_argument("--mirror-canonical", action="store_true")
    args = parser.parse_args()

    excluded = set()
    excluded_loaded = 0
    for path in args.excluded:
        for network in load_networks(path, args.n):
            if len(network) != args.length:
                continue
            excluded_loaded += 1
            excluded.add(
                network_key(args.n, network, args.mirror_canonical)
            )

    retained = {}
    candidate_loaded = 0
    for network in load_networks(args.candidates, args.n):
        candidate_loaded += 1
        if len(network) != args.length:
            raise RuntimeError("candidate has unexpected length")
        key = network_key(args.n, network, args.mirror_canonical)
        if key not in excluded:
            retained.setdefault(key, tuple(network))

    scored = []
    for network in retained.values():
        bit_parallel = score_bit_parallel(args.n, network)
        scalar = verify_scalar(args.n, network)
        if (
            bit_parallel["valid"] != scalar["valid"]
            or bit_parallel["failing_input_count"]
            != scalar["failing_input_count"]
        ):
            raise RuntimeError(
                "bit-parallel/scalar disagreement while subtracting"
            )
        if bit_parallel["failing_input_count"] > args.max_failures:
            raise RuntimeError("candidate exceeds --max-failures")
        scored.append((network, bit_parallel, scalar))

    scored.sort(
        key=lambda item: (
            item[1]["failing_input_count"],
            item[1]["inversion_events"],
            item[0],
        )
    )
    output = []
    for identifier, (network, score, scalar) in enumerate(scored, start=1):
        output.append(
            {
                "n": args.n,
                "length": args.length,
                "valid": score["valid"],
                "source": "verified candidate corpus set difference",
                "id": identifier,
                "candidate_sha256": candidate_sha256(network),
                "failing_inputs": scalar["failing_inputs"],
                "inversion_events": score["inversion_events"],
                "actions": [list(comparator) for comparator in network],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        "candidates={} excluded_entries={} excluded_keys={} retained={} "
        "scalar_verified={} output={}".format(
            candidate_loaded,
            excluded_loaded,
            len(excluded),
            len(output),
            len(output),
            args.output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
