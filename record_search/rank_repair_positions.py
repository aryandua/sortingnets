#!/usr/bin/env python3
"""Rank mutable positions by their best exact one-comparator repair."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import multiprocessing
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from verifier import (
    Comparator,
    bit_parallel_prefix_states,
    load_networks,
    score_bit_parallel,
    score_bit_parallel_from_state,
    verify_scalar,
)


def comparator_table(n: int) -> List[Comparator]:
    return list(itertools.combinations(range(n), 2))


def candidate_hash(network: List[Comparator]) -> str:
    canonical = json.dumps(
        [list(comparator) for comparator in network],
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(canonical).hexdigest()


def rank_candidate(
    task: Tuple[int, int, List[Comparator], int, str, int],
) -> Tuple[int, Dict[str, object]]:
    (
        candidate_index,
        n,
        network,
        top,
        objective_name,
        actions_per_position,
    ) = task
    comparators = comparator_table(n)
    original_score = score_bit_parallel(n, network)
    prefix_states = bit_parallel_prefix_states(n, network)
    suffixes = [
        tuple(network[position + 1 :])
        for position in range(len(network))
    ]
    position_scores: List[Tuple[Tuple[int, int], int]] = []
    details = []
    for position, original in enumerate(network):
        best: Optional[Tuple[int, int]] = None
        best_replacements = 0
        replacement_scores = []
        for action_id, replacement in enumerate(comparators):
            if replacement == original:
                continue
            score = score_bit_parallel_from_state(
                n,
                prefix_states[position],
                itertools.chain((replacement,), suffixes[position]),
            )
            pair = (
                score["failing_input_count"],
                score["inversion_events"],
            )
            if objective_name == "inversions":
                pair = (pair[1], pair[0])
            replacement_scores.append(
                (pair, action_id, replacement)
            )
            if best is None or pair < best:
                best = pair
                best_replacements = 1
            elif pair == best:
                best_replacements += 1
        assert best is not None
        failures, inversions = best
        if objective_name == "inversions":
            failures, inversions = inversions, failures
        position_scores.append((best, position))
        detail = {
            "position": position,
            "best_failing_inputs": failures,
            "best_inversion_events": inversions,
            "tied_replacements": best_replacements,
            "best_replacement": list(
                min(replacement_scores)[2]
            ),
        }
        if actions_per_position:
            replacement_scores.sort()
            detail["ranked_replacements"] = [
                {
                    "action_id": action_id,
                    "comparator": list(replacement),
                    "failing_input_count": (
                        pair[1]
                        if objective_name == "inversions"
                        else pair[0]
                    ),
                    "inversion_events": (
                        pair[0]
                        if objective_name == "inversions"
                        else pair[1]
                    ),
                }
                for pair, action_id, replacement
                in replacement_scores[:actions_per_position]
            ]
        details.append(detail)

    position_scores.sort()
    ranked_positions = [
        position for _score, position in position_scores
    ]
    top_positions = sorted(ranked_positions[:top])
    result: Dict[str, object] = {
        "n": n,
        "length": len(network),
        "source_candidate_index": candidate_index,
        "candidate_sha256": candidate_hash(network),
        "initial_failing_inputs": original_score[
            "failing_input_count"
        ],
        "initial_inversion_events": original_score[
            "inversion_events"
        ],
        "objective": objective_name,
        "top_positions": top_positions,
        # Make the ranking output directly consumable by the shared SAT
        # repair queue while retaining the full ranking provenance.
        "mutable_positions": top_positions,
        "ranked_positions": ranked_positions,
        "position_scores": details,
        "actions": [
            list(comparator) for comparator in network
        ],
    }
    return candidate_index, result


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
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--actions-per-position",
        type=int,
        default=0,
        help="retain this many exact replacement actions per position",
    )
    args = parser.parse_args()
    if args.top < 1 or args.top > args.length:
        raise SystemExit("--top is outside the network length")
    if args.workers < 1:
        raise SystemExit("--workers must be positive")
    if not 0 <= args.actions_per_position < len(
        comparator_table(args.n)
    ):
        raise SystemExit(
            "--actions-per-position is outside the comparator alphabet"
        )

    candidates = load_networks(args.candidates, args.n)
    tasks = []
    for candidate_index, network in enumerate(candidates):
        if len(network) != args.length:
            raise RuntimeError("candidate has unexpected length")
        tasks.append(
            (
                candidate_index,
                args.n,
                list(network),
                args.top,
                args.objective,
                args.actions_per_position,
            )
        )
    ranked = []

    def retain_and_report(
        item: Tuple[int, Dict[str, object]]
    ) -> None:
        ranked.append(item)
        candidate_index, result = item
        print(
            "candidate={} completed={}/{} top_positions={}".format(
                candidate_index,
                len(ranked),
                len(tasks),
                ",".join(
                    str(position)
                    for position in result["top_positions"]
                ),
            ),
            flush=True,
        )

    if args.workers == 1:
        for task in tasks:
            retain_and_report(rank_candidate(task))
    else:
        with multiprocessing.Pool(args.workers) as pool:
            for item in pool.imap_unordered(
                rank_candidate, tasks, chunksize=1
            ):
                retain_and_report(item)
    ranked.sort()
    results = [result for _index, result in ranked]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(results, separators=(",", ":")) + "\n"
    )
    for result in results:
        for detail in result["position_scores"]:
            if int(detail["best_failing_inputs"]) != 0:
                continue
            network = [
                tuple(comparator)
                for comparator in result["actions"]
            ]
            position = int(detail["position"])
            network[position] = tuple(detail["best_replacement"])
            bit_parallel = score_bit_parallel(args.n, network)
            scalar = verify_scalar(args.n, network)
            if not bit_parallel["valid"] or not scalar["valid"]:
                raise RuntimeError(
                    "ranked radius-one record failed independent verification"
                )
            record = {
                "n": args.n,
                "length": len(network),
                "valid": True,
                "source": "exact ranked one-comparator replacement",
                "source_candidate_index": result[
                    "source_candidate_index"
                ],
                "replaced_position": position,
                "candidate_sha256": candidate_hash(network),
                "actions": [
                    list(comparator) for comparator in network
                ],
            }
            record_path = args.output.with_name(
                args.output.stem + "_record_candidate.json"
            )
            record_path.write_text(json.dumps(record, indent=2) + "\n")
            print(
                "RECORD CANDIDATE FOUND "
                f"ranked_radius1 position={position} "
                f"hash={record['candidate_sha256']} "
                f"output={record_path}",
                flush=True,
            )
            return 10
    print(
        "candidates={} output={}".format(len(results), args.output)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
