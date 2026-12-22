#!/usr/bin/env python3
"""Extract and independently verify valid sorting networks from GPU checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path

from verifier import score_bit_parallel, verify_scalar


def comparator_table(n: int) -> list[tuple[int, int]]:
    return [
        (left, right)
        for left in range(n)
        for right in range(left + 1, n)
    ]


def checkpoint_candidates(
    path: Path, n: int, length: int
) -> tuple[int, str, list[tuple[tuple[int, int], ...]]]:
    lines = path.read_text().splitlines()
    if len(lines) < 4 or lines[0] != "SORTINGNETS_CHECKPOINT_V3":
        raise RuntimeError(f"{path} is not a V3 checkpoint")
    generation = int(lines[1])
    population_size = int(lines[3])
    if len(lines) != population_size + 4:
        raise RuntimeError(f"{path} is truncated")

    comparators = comparator_table(n)
    networks = []
    for line_number, line in enumerate(lines[4:], start=5):
        fields = [int(field) for field in line.split()]
        if len(fields) != 7 + length:
            raise RuntimeError(
                f"{path}:{line_number} has the wrong field count"
            )
        identifiers = fields[7:]
        if any(
            identifier < 0 or identifier >= len(comparators)
            for identifier in identifiers
        ):
            raise RuntimeError(
                f"{path}:{line_number} contains an identity or invalid action"
            )
        networks.append(
            tuple(comparators[identifier] for identifier in identifiers)
        )
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return generation, digest, networks


def mirror_network(
    n: int, network: tuple[tuple[int, int], ...]
) -> tuple[tuple[int, int], ...]:
    return tuple(
        (n - 1 - right, n - 1 - left) for left, right in network
    )


def verify_parent(
    task: tuple[int, tuple[tuple[int, int], ...], bool],
) -> tuple[tuple[int, int], ...]:
    n, network, scalar = task
    score = score_bit_parallel(n, network)
    if not score["valid"]:
        raise RuntimeError(
            "checkpoint contains a non-sorting parent: "
            f"{score['failing_input_count']} failing inputs"
        )
    if scalar and not verify_scalar(n, network)["valid"]:
        raise RuntimeError("scalar verification rejected a parent")
    return network


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("checkpoints", nargs="+", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--include-mirrors", action="store_true")
    parser.add_argument("--scalar", action="store_true")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel exact-verification processes",
    )
    args = parser.parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be positive")

    provenance = []
    unique = set()
    input_count = 0
    for path in args.checkpoints:
        generation, digest, networks = checkpoint_candidates(
            path, args.n, args.length
        )
        input_count += len(networks)
        provenance.append(
            {
                "path": str(path),
                "generation": generation,
                "checkpoint_sha256": digest,
                "population": len(networks),
            }
        )
        for network in networks:
            unique.add(network)
            if args.include_mirrors:
                unique.add(mirror_network(args.n, network))

    tasks = [
        (args.n, network, args.scalar) for network in sorted(unique)
    ]
    if args.workers == 1:
        verified = [verify_parent(task) for task in tasks]
    else:
        with multiprocessing.Pool(args.workers) as pool:
            verified = list(
                pool.imap(verify_parent, tasks, chunksize=1)
            )

    output = []
    for network in verified:
        actions = [list(comparator) for comparator in network]
        canonical = json.dumps(actions, separators=(",", ":")).encode()
        output.append(
            {
                "n": args.n,
                "length": args.length,
                "valid": True,
                "source": "verified GPU parent-walk checkpoint",
                "candidate_sha256": hashlib.sha256(
                    canonical
                ).hexdigest(),
                "actions": actions,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    metadata = args.output.with_suffix(args.output.suffix + ".metadata.json")
    metadata.write_text(
        json.dumps(
            {
                "n": args.n,
                "length": args.length,
                "input_networks": input_count,
                "unique_networks": len(output),
                "include_mirrors": args.include_mirrors,
                "scalar_verified": args.scalar,
                "sources": provenance,
            },
            indent=2,
        )
        + "\n"
    )
    print(
        f"input={input_count} unique={len(output)} "
        f"output={args.output} metadata={metadata}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
