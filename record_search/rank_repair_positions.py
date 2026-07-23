#!/usr/bin/env python3
"""Rank mutable positions by their best exact one-comparator repair."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from verifier import Comparator, load_networks, score_bit_parallel


def comparator_table(n: int) -> List[Comparator]:
    return list(itertools.combinations(range(n), 2))


def candidate_hash(network: List[Comparator]) -> str:
    canonical = json.dumps(
        [list(comparator) for comparator in network],
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(canonical).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--top", type=int, default=10)
    parser.add_argument(
        "--objective",
        choices=("failures", "inversions"),
        default="failures",
    )
    args = parser.parse_args()
    if args.top < 1 or args.top > args.length:
        raise SystemExit("--top is outside the network length")

    candidates = load_networks(args.candidates, args.n)
    comparators = comparator_table(args.n)
    results: List[Dict[str, object]] = []
    for candidate_index, network in enumerate(candidates):
        if len(network) != args.length:
            raise RuntimeError("candidate has unexpected length")
        original_score = score_bit_parallel(args.n, network)
        position_scores: List[Tuple[Tuple[int, int], int]] = []
        details = []
        for position, original in enumerate(network):
            best: Optional[Tuple[int, int]] = None
            best_replacements = 0
            for replacement in comparators:
                if replacement == original:
                    continue
                mutated = list(network)
                mutated[position] = replacement
                score = score_bit_parallel(args.n, mutated)
                pair = (
                    score["failing_input_count"],
                    score["inversion_events"],
                )
                if args.objective == "inversions":
                    pair = (pair[1], pair[0])
                if best is None or pair < best:
                    best = pair
                    best_replacements = 1
                elif pair == best:
                    best_replacements += 1
            assert best is not None
            failures, inversions = best
            if args.objective == "inversions":
                failures, inversions = inversions, failures
            position_scores.append((best, position))
            details.append(
                {
                    "position": position,
                    "best_failing_inputs": failures,
                    "best_inversion_events": inversions,
                    "tied_replacements": best_replacements,
                }
            )

        position_scores.sort()
        ranked_positions = [
            position for _score, position in position_scores
        ]
        results.append(
            {
                "n": args.n,
                "length": args.length,
                "source_candidate_index": candidate_index,
                "candidate_sha256": candidate_hash(network),
                "initial_failing_inputs": original_score[
                    "failing_input_count"
                ],
                "initial_inversion_events": original_score[
                    "inversion_events"
                ],
                "objective": args.objective,
                "top_positions": sorted(ranked_positions[: args.top]),
                "ranked_positions": ranked_positions,
                "position_scores": details,
                "actions": [
                    list(comparator) for comparator in network
                ],
            }
        )
        print(
            "candidate={} top_positions={}".format(
                candidate_index,
                ",".join(
                    str(position)
                    for position in results[-1]["top_positions"]
                ),
            ),
            flush=True,
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2) + "\n")
    print(
        "candidates={} output={}".format(len(results), args.output)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
