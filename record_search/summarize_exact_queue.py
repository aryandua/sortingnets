#!/usr/bin/env python3
"""Independently verify and summarize a completed exact GPU queue."""

from __future__ import annotations

import argparse
import hashlib
import json
import multiprocessing
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, Sequence, Tuple

from merge_candidate_corpora import candidate_sha256, mask_values
from subtract_candidate_corpora import network_key
from verifier import normalize_network, score_bit_parallel, verify_scalar

Comparator = Tuple[int, int]
Network = Tuple[Comparator, ...]


def score_network(task: tuple[int, Network]) -> tuple[Network, dict, dict]:
    n, network = task
    return network, score_bit_parallel(n, network), verify_scalar(n, network)


def verify_best_candidates(
    n: int,
    length: int,
    candidates: Iterable[Network],
    workers: int,
) -> list[tuple[Network, dict]]:
    unique = sorted(set(candidates))
    tasks = [(n, network) for network in unique]
    if workers == 1:
        checked = [score_network(task) for task in tasks]
    else:
        with multiprocessing.Pool(workers) as pool:
            checked = list(pool.imap(score_network, tasks, chunksize=1))

    verified = []
    for network, exact, scalar in checked:
        if len(network) != length:
            raise RuntimeError(
                "best candidate has length {}, expected {}".format(
                    len(network), length
                )
            )
        if (
            exact["valid"] != scalar["valid"]
            or exact["failing_input_count"] != scalar["failing_input_count"]
        ):
            raise RuntimeError("bit-parallel/scalar verifier disagreement")
        verified.append((network, exact))
    return verified


def candidate_corpus(n: int, length: int, verified: Sequence[tuple[Network, dict]]):
    ordered = sorted(
        verified,
        key=lambda item: (
            item[1]["failing_input_count"],
            item[1]["inversion_events"],
            item[0],
        ),
    )
    return [
        {
            "n": n,
            "length": length,
            "valid": score["valid"],
            "source": "deduplicated exact-scored candidate corpus",
            "id": identifier,
            "candidate_sha256": candidate_sha256(network),
            "failing_inputs": mask_values(score["failure_mask"]),
            "inversion_events": score["inversion_events"],
            "actions": [list(comparator) for comparator in network],
        }
        for identifier, (network, score) in enumerate(ordered, start=1)
    ]


def summarize(
    run_root: Path,
    source_templates: Path,
    n: int,
    length: int,
    workers: int,
) -> tuple[Dict[str, Any], list[dict]]:
    source_value = json.loads(source_templates.read_text())
    if not isinstance(source_value, list) or not source_value:
        raise RuntimeError("source templates must be a non-empty JSON list")

    expected = len(source_value)
    entries = []
    networks = []
    reported_by_network: Dict[Network, tuple[int, int]] = {}
    for index in range(expected):
        template_dir = run_root / "template{}".format(index)
        status_path = template_dir / "status.json"
        best_path = template_dir / "best_candidate.json"
        if not status_path.is_file() or not best_path.is_file():
            continue

        status = json.loads(status_path.read_text())
        best = json.loads(best_path.read_text())
        network = tuple(normalize_network(best["actions"], n))
        networks.append(network)
        reported_by_network[network] = (
            int(best["failing_input_count"]),
            int(best["inversion_events"]),
        )
        entries.append(
            {
                "template_index": index,
                "phase": status["phase"],
                "generation": int(status["generation"]),
                "candidates_evaluated": int(status["candidates_evaluated"]),
                "elapsed_seconds": float(status["elapsed_seconds"]),
                "gpu_kernel_seconds": float(status["gpu_kernel_seconds"]),
                "best_failing_input_count": int(best["failing_input_count"]),
                "best_inversion_events": int(best["inversion_events"]),
                "best_candidate_sha256": candidate_sha256(network),
                "best_candidate_mirror_key": [
                    list(comparator) for comparator in network_key(n, network, True)
                ],
            }
        )

    verified = verify_best_candidates(n, length, networks, workers)
    exact_by_network = dict(verified)
    for network, reported in reported_by_network.items():
        exact = exact_by_network[network]
        observed = (
            exact["failing_input_count"],
            exact["inversion_events"],
        )
        if reported != observed:
            raise RuntimeError(
                "GPU/independent score disagreement: reported={} observed={}".format(
                    reported, observed
                )
            )

    verified_record_indices = []
    histogram = Counter()
    for entry, network in zip(entries, networks):
        exact = exact_by_network[network]
        score = (
            exact["failing_input_count"],
            exact["inversion_events"],
        )
        histogram[score] += 1
        if exact["valid"]:
            verified_record_indices.append(entry["template_index"])

    summary = {
        "n": n,
        "length": length,
        "source_templates": str(source_templates),
        "source_templates_sha256": hashlib.sha256(
            source_templates.read_bytes()
        ).hexdigest(),
        "run_root": str(run_root),
        "expected_templates": expected,
        "completed_templates": len(entries),
        "all_complete": len(entries) == expected
        and all(entry["phase"] == "stopped" for entry in entries),
        "total_candidates_evaluated": sum(
            entry["candidates_evaluated"] for entry in entries
        ),
        "total_elapsed_seconds": round(
            sum(entry["elapsed_seconds"] for entry in entries), 3
        ),
        "total_gpu_kernel_seconds": round(
            sum(entry["gpu_kernel_seconds"] for entry in entries), 3
        ),
        "best_score_histogram": [
            {
                "failing_input_count": failures,
                "inversion_events": inversions,
                "count": count,
            }
            for (failures, inversions), count in sorted(histogram.items())
        ],
        "verified_record_indices": verified_record_indices,
        "templates": entries,
    }
    return summary, candidate_corpus(n, length, verified)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("source_templates", type=Path)
    parser.add_argument("summary_output", type=Path)
    parser.add_argument("verified_bests_output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if args.workers < 1:
        raise SystemExit("--workers must be positive")

    summary, bests = summarize(
        args.run_root,
        args.source_templates,
        args.n,
        args.length,
        args.workers,
    )
    if not summary["all_complete"]:
        raise SystemExit(
            "queue incomplete: {}/{} templates".format(
                summary["completed_templates"], summary["expected_templates"]
            )
        )

    args.summary_output.parent.mkdir(parents=True, exist_ok=True)
    args.verified_bests_output.parent.mkdir(parents=True, exist_ok=True)
    args.summary_output.write_text(json.dumps(summary, indent=2) + "\n")
    args.verified_bests_output.write_text(json.dumps(bests, indent=2) + "\n")
    print(
        "templates={} candidates_evaluated={} unique_scalar_verified_bests={} "
        "records={} summary={} bests={}".format(
            summary["completed_templates"],
            summary["total_candidates_evaluated"],
            len(bests),
            len(summary["verified_record_indices"]),
            args.summary_output,
            args.verified_bests_output,
        )
    )
    return 10 if summary["verified_record_indices"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
