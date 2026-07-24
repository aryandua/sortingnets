#!/usr/bin/env python3
"""Build diverse first-edit pivots for an exact second-edit GPU search.

The full two-replacement neighborhood of a length-70, 17-input network has
roughly 45 million members.  This builder selects a compact set of promising
first replacements, preserving diversity by exact failure mask.  Running the
ordinary exhaustive radius-one GPU pass over the resulting corpus then checks
every possible second replacement from every selected pivot.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from verifier import Comparator, score_bit_parallel, verify_scalar


@dataclass(frozen=True)
class Pivot:
    source_index: int
    position: int
    action_id: int
    comparator: Comparator
    failing_inputs: int
    inversion_events: int
    failure_mask: int
    actions: tuple[Comparator, ...]

    @property
    def objective(self) -> tuple[int, int, int, int]:
        return (
            self.failing_inputs,
            self.inversion_events,
            self.position,
            self.action_id,
        )


def network_sha256(network: Sequence[Comparator]) -> str:
    encoded = json.dumps(
        [list(comparator) for comparator in network],
        separators=(",", ":"),
    ).encode()
    return hashlib.sha256(encoded).hexdigest()


def failure_mask_sha256(failure_mask: int, n: int) -> str:
    return hashlib.sha256(
        failure_mask.to_bytes((1 << n) // 8, byteorder="little")
    ).hexdigest()


def pivot_candidates(
    source_index: int,
    item: dict[str, Any],
    *,
    max_failures: int,
) -> list[Pivot]:
    network = tuple(
        (int(comparator[0]), int(comparator[1]))
        for comparator in item["actions"]
    )
    pivots: list[Pivot] = []
    for position_row in item["position_scores"]:
        position = int(position_row["position"])
        original = network[position]
        for replacement_row in position_row.get(
            "ranked_replacements", []
        ):
            replacement = tuple(
                int(wire) for wire in replacement_row["comparator"]
            )
            if replacement == original:
                continue
            mutated = list(network)
            mutated[position] = replacement
            score = score_bit_parallel(item["n"], mutated)
            if score["valid"]:
                raise RuntimeError(
                    "one-edit record found while building pivots: "
                    f"source={source_index} position={position} "
                    f"replacement={replacement}"
                )
            if score["failing_input_count"] > max_failures:
                continue
            pivots.append(
                Pivot(
                    source_index=source_index,
                    position=position,
                    action_id=int(replacement_row["action_id"]),
                    comparator=replacement,
                    failing_inputs=score["failing_input_count"],
                    inversion_events=score["inversion_events"],
                    failure_mask=score["failure_mask"],
                    actions=tuple(mutated),
                )
            )
    return pivots


def select_diverse_pivots(
    candidates: Sequence[Pivot],
    *,
    max_per_mask: int,
    max_per_source: int,
) -> list[Pivot]:
    by_mask: dict[int, list[Pivot]] = {}
    for pivot in sorted(candidates, key=lambda item: item.objective):
        bucket = by_mask.setdefault(pivot.failure_mask, [])
        if len(bucket) < max_per_mask:
            bucket.append(pivot)

    # Round-robin across objective tiers avoids allowing one common mask to
    # consume the corpus while still prioritizing the strongest exact scores.
    selected: list[Pivot] = []
    for rank in range(max_per_mask):
        tier = sorted(
            (
                bucket[rank]
                for bucket in by_mask.values()
                if rank < len(bucket)
            ),
            key=lambda item: item.objective,
        )
        remaining = max_per_source - len(selected)
        selected.extend(tier[:remaining])
        if len(selected) == max_per_source:
            break
    return selected


def build_source_pivots(
    task: tuple[
        int,
        dict[str, Any],
        int,
        int,
        int,
        int,
        int,
        bool,
    ],
) -> tuple[int, dict[str, Any], list[Pivot], int, int]:
    (
        source_index,
        item,
        n,
        length,
        max_failures,
        max_per_mask,
        max_per_source,
        scalar_sources,
    ) = task
    if int(item["n"]) != n:
        raise RuntimeError("source n does not match --n")
    source = tuple(
        (int(comparator[0]), int(comparator[1]))
        for comparator in item["actions"]
    )
    if len(source) != length:
        raise RuntimeError("source length does not match --length")
    source_score = score_bit_parallel(n, source)
    if source_score["valid"]:
        raise RuntimeError("pivot source is already a valid sorter")
    if scalar_sources:
        scalar = verify_scalar(n, source)
        if (
            scalar["valid"] != source_score["valid"]
            or scalar["failing_input_count"]
            != source_score["failing_input_count"]
        ):
            raise RuntimeError(
                f"scalar disagreement for source {source_index}"
            )

    candidates = pivot_candidates(
        source_index,
        item,
        max_failures=max_failures,
    )
    selected = select_diverse_pivots(
        candidates,
        max_per_mask=max_per_mask,
        max_per_source=max_per_source,
    )
    return (
        source_index,
        item,
        selected,
        len(candidates),
        len({pivot.failure_mask for pivot in candidates}),
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ranked_candidates", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--max-failures", type=int, default=8)
    parser.add_argument("--max-per-mask", type=int, default=2)
    parser.add_argument("--max-per-source", type=int, default=64)
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="parallel exact-scoring processes",
    )
    parser.add_argument(
        "--scalar-sources",
        action="store_true",
        help="independently scalar-verify every source before expansion",
    )
    args = parser.parse_args()
    if args.max_failures < 1:
        raise SystemExit("--max-failures must be positive")
    if args.max_per_mask < 1:
        raise SystemExit("--max-per-mask must be positive")
    if args.max_per_source < 1:
        raise SystemExit("--max-per-source must be positive")
    if args.workers < 1:
        raise SystemExit("--workers must be positive")

    source_items = json.loads(args.ranked_candidates.read_text())
    missing_replacement_rows = [
        source_index
        for source_index, item in enumerate(source_items)
        if not any(
            position_row.get("ranked_replacements")
            for position_row in item.get("position_scores", [])
        )
    ]
    if missing_replacement_rows:
        preview = ",".join(
            str(source_index)
            for source_index in missing_replacement_rows[:8]
        )
        raise RuntimeError(
            "ranked candidate rows contain no replacement actions "
            f"(source indices {preview}); rerun rank_repair_positions.py "
            "with --actions-per-position greater than zero"
        )
    output_items = []
    seen_networks: set[tuple[Comparator, ...]] = set()
    per_source = []
    tasks = [
        (
            source_index,
            item,
            args.n,
            args.length,
            args.max_failures,
            args.max_per_mask,
            args.max_per_source,
            args.scalar_sources,
        )
        for source_index, item in enumerate(source_items)
    ]
    if args.workers == 1:
        source_results = [
            build_source_pivots(task) for task in tasks
        ]
    else:
        with multiprocessing.Pool(
            min(args.workers, len(tasks))
        ) as pool:
            source_results = list(
                pool.imap(
                    build_source_pivots,
                    tasks,
                    chunksize=1,
                )
            )

    for (
        source_index,
        item,
        selected,
        eligible_count,
        distinct_mask_count,
    ) in source_results:
        source_added = 0
        for pivot in selected:
            if pivot.actions in seen_networks:
                continue
            seen_networks.add(pivot.actions)
            output_items.append(
                {
                    "n": args.n,
                    "length": args.length,
                    "source_candidate_index": pivot.source_index,
                    "source_candidate_sha256": item[
                        "candidate_sha256"
                    ],
                    "candidate_sha256": network_sha256(pivot.actions),
                    "first_edit": {
                        "position": pivot.position,
                        "action_id": pivot.action_id,
                        "comparator": list(pivot.comparator),
                    },
                    "failing_input_count": pivot.failing_inputs,
                    "inversion_events": pivot.inversion_events,
                    "failure_mask_sha256": failure_mask_sha256(
                        pivot.failure_mask, args.n
                    ),
                    "actions": [
                        list(comparator) for comparator in pivot.actions
                    ],
                }
            )
            source_added += 1
        per_source.append(
            {
                "source_candidate_index": source_index,
                "eligible_pivots": eligible_count,
                "selected_pivots": source_added,
                "distinct_failure_masks": distinct_mask_count,
            }
        )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(output_items, separators=(",", ":")) + "\n"
    )
    manifest = {
        "source": str(args.ranked_candidates),
        "n": args.n,
        "length": args.length,
        "source_candidates": len(source_items),
        "pivots": len(output_items),
        "max_failures": args.max_failures,
        "max_per_mask": args.max_per_mask,
        "max_per_source": args.max_per_source,
        "workers": args.workers,
        "second_edits_per_pivot": args.length
        * ((args.n * (args.n - 1) // 2) - 1),
        "per_source": per_source,
    }
    manifest_path = args.output.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(manifest, separators=(",", ":")) + "\n"
    )
    print(
        "sources={} pivots={} second_edit_evaluations={} output={} "
        "manifest={}".format(
            len(source_items),
            len(output_items),
            len(output_items) * manifest["second_edits_per_pivot"],
            args.output,
            manifest_path,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
