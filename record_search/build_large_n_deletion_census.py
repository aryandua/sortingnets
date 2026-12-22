#!/usr/bin/env python3
"""Build exact SAT counterexample basins for every one-comparator deletion."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from pathlib import Path
from typing import Any, Sequence

from fixed_network_sat import (
    canonical_network_sha256,
    load_fixed_network,
    verify_fixed_network,
)
from verifier import Comparator


def inversion_count(value: int, n: int) -> int:
    total = 0
    for left in range(n - 1):
        if (value >> left) & 1:
            continue
        for right in range(left + 1, n):
            total += (value >> right) & 1
    return total


def audit_deletion(
    task: tuple[
        int, tuple[Comparator, ...], int, str, int
    ]
) -> dict[str, Any]:
    n, network, deleted_position, solver_name, counterexample_limit = task
    child = network[:deleted_position] + network[deleted_position + 1 :]
    result = verify_fixed_network(
        n,
        child,
        solver_name=solver_name,
        counterexample_limit=counterexample_limit,
    )
    output_inversions = [
        inversion_count(value, n)
        for value in result["counterexample_outputs"]
    ]
    return {
        "deleted_position": deleted_position,
        "deleted_comparator": list(network[deleted_position]),
        "candidate_sha256": canonical_network_sha256(child),
        "valid": result["valid"],
        "counterexamples": result["counterexamples"],
        "counterexample_outputs": result["counterexample_outputs"],
        "counterexamples_exhausted": result[
            "counterexamples_exhausted"
        ],
        "sampled_failure_count": len(result["counterexamples"]),
        "sampled_inversion_events": sum(output_inversions),
        "solve_seconds": result["solve_seconds"],
    }


def corpus_sha256(candidates: Sequence[dict[str, Any]]) -> str:
    encoded = json.dumps(
        candidates, sort_keys=True, separators=(",", ":")
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int)
    parser.add_argument("--solver", default="cadical195")
    parser.add_argument("--counterexamples", type=int, default=32)
    parser.add_argument(
        "--workers",
        type=int,
        default=max(1, min(16, multiprocessing.cpu_count())),
    )
    parser.add_argument(
        "--record-output",
        type=Path,
        help="write any exact-valid deletion as a record candidate",
    )
    args = parser.parse_args()
    if args.counterexamples < 1:
        raise SystemExit("--counterexamples must be positive")
    if args.workers < 1:
        raise SystemExit("--workers must be positive")

    n, loaded = load_fixed_network(args.seed, args.n)
    network = tuple(loaded)
    tasks = [
        (
            n,
            network,
            deleted_position,
            args.solver,
            args.counterexamples,
        )
        for deleted_position in range(len(network))
    ]
    if args.workers == 1:
        candidates = [audit_deletion(task) for task in tasks]
    else:
        with multiprocessing.Pool(args.workers) as pool:
            candidates = list(pool.imap_unordered(audit_deletion, tasks))
    candidates.sort(key=lambda item: item["deleted_position"])

    counterexample_pool = sorted(
        {
            value
            for candidate in candidates
            for value in candidate["counterexamples"]
        }
    )
    records = [
        candidate for candidate in candidates if candidate["valid"]
    ]
    output = {
        "n": n,
        "source_length": len(network),
        "target_length": len(network) - 1,
        "source_sha256": canonical_network_sha256(network),
        "method": f"parallel-fixed-network-cnf-{args.solver}",
        "counterexample_limit_per_deletion": args.counterexamples,
        "candidate_count": len(candidates),
        "valid_record_count": len(records),
        "counterexample_pool_size": len(counterexample_pool),
        "counterexample_pool": counterexample_pool,
        "candidate_corpus_sha256": corpus_sha256(candidates),
        "candidates": candidates,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(
        json.dumps(output, separators=(",", ":")) + "\n"
    )
    temporary.replace(args.output)

    if records and args.record_output is not None:
        position = records[0]["deleted_position"]
        record = network[:position] + network[position + 1 :]
        args.record_output.parent.mkdir(parents=True, exist_ok=True)
        temporary = args.record_output.with_suffix(
            args.record_output.suffix + ".tmp"
        )
        temporary.write_text(
            json.dumps(
                {
                    "n": n,
                    "length": len(record),
                    "valid": True,
                    "method": output["method"],
                    "source_sha256": output["source_sha256"],
                    "deleted_position": position,
                    "network_sha256": canonical_network_sha256(record),
                    "actions": [list(comparator) for comparator in record],
                },
                separators=(",", ":"),
            )
            + "\n"
        )
        temporary.replace(args.record_output)

    print(
        "n={} source_length={} candidates={} records={} "
        "counterexample_pool={} corpus_sha256={} output={}".format(
            n,
            len(network),
            len(candidates),
            len(records),
            len(counterexample_pool),
            output["candidate_corpus_sha256"],
            args.output,
        ),
        flush=True,
    )
    return 10 if records else 0


if __name__ == "__main__":
    raise SystemExit(main())
