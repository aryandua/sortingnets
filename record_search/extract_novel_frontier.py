#!/usr/bin/env python3
"""Extract scalar-verified frontier genotypes absent from known corpora."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from verifier import load_networks, score_bit_parallel, verify_scalar

Network = tuple[tuple[int, int], ...]


def mirror_network(n: int, network: Network) -> Network:
    return tuple(
        (n - 1 - right, n - 1 - left) for left, right in network
    )


def canonical_network(n: int, network: Network) -> Network:
    return min(network, mirror_network(n, network))


def network_sha256(network: Network) -> str:
    encoded = json.dumps(
        [list(comparator) for comparator in network],
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("frontiers", nargs="+", type=Path)
    parser.add_argument("--known", nargs="+", type=Path, required=True)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--failures", type=int, required=True)
    args = parser.parse_args()

    known = set()
    for path in args.known:
        for loaded in load_networks(path, args.n):
            network = tuple(loaded)
            if len(network) != args.length:
                raise RuntimeError(f"{path} contains the wrong length")
            known.add(canonical_network(args.n, network))

    selected: dict[Network, dict] = {}
    matching = 0
    considered = 0
    for path in args.frontiers:
        data = json.loads(path.read_text())
        entries = data if isinstance(data, list) else [data]
        for entry in entries:
            if not isinstance(entry, dict) or "actions" not in entry:
                continue
            network = tuple(
                tuple(comparator) for comparator in entry["actions"]
            )
            if len(network) != args.length:
                continue
            score = score_bit_parallel(args.n, network)
            if score["failing_input_count"] != args.failures:
                continue
            considered += 1
            canonical = canonical_network(args.n, network)
            if canonical in known:
                matching += 1
                continue
            selected.setdefault(canonical, score)

    output = []
    for network, score in sorted(
        selected.items(),
        key=lambda item: (
            item[1]["failing_input_count"],
            item[1]["inversion_events"],
            item[0],
        ),
    ):
        scalar = verify_scalar(args.n, network)
        if len(scalar["failing_inputs"]) != args.failures:
            raise RuntimeError("bit-parallel/scalar verifier disagreement")
        output.append(
            {
                "n": args.n,
                "length": args.length,
                "valid": False,
                "source": "novel scalar-verified Q frontier genotype",
                "candidate_sha256": network_sha256(network),
                "failing_inputs": scalar["failing_inputs"],
                "inversion_events": score["inversion_events"],
                "actions": [
                    list(comparator) for comparator in network
                ],
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        f"considered={considered} known_matches={matching} "
        f"novel_canonical_genotypes={len(output)} output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
