#!/usr/bin/env python3
"""Consolidate a completed per-template GPU queue into a small manifest."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from subtract_candidate_corpora import network_key
from verifier import load_networks, score_bit_parallel


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("templates", type=Path)
    parser.add_argument("run_root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--length", type=int, required=True)
    parser.add_argument("--require-complete", action="store_true")
    args = parser.parse_args()

    templates = list(load_networks(args.templates, args.n))
    rows = []
    score_histogram: Counter[tuple[int, int]] = Counter()
    completed = 0
    records = []
    total_evaluated = 0
    total_elapsed = 0.0
    total_kernel_seconds = 0.0
    for index, template in enumerate(templates):
        if len(template) != args.length:
            raise RuntimeError("template has unexpected length")
        template_dir = args.run_root / f"template{index}"
        status_path = template_dir / "status.json"
        best_path = template_dir / "best_candidate.json"
        if not status_path.is_file() or not best_path.is_file():
            if args.require_complete:
                raise RuntimeError(
                    f"template {index} is missing final artifacts"
                )
            continue
        status = json.loads(status_path.read_text())
        best_object = json.loads(best_path.read_text())
        best_network = list(load_networks(best_path, args.n))[0]
        if len(best_network) != args.length:
            raise RuntimeError("best candidate has unexpected length")
        independent = score_bit_parallel(args.n, best_network)
        expected = (
            int(status["best_failing_input_count"]),
            int(status["best_inversion_events"]),
        )
        observed = (
            int(independent["failing_input_count"]),
            int(independent["inversion_events"]),
        )
        if expected != observed:
            raise RuntimeError(
                f"template {index} status/verifier mismatch: "
                f"{expected} != {observed}"
            )
        if bool(best_object.get("valid", False)) != bool(
            independent["valid"]
        ):
            raise RuntimeError(
                f"template {index} validity metadata mismatch"
            )
        completed += 1
        evaluated = int(status["candidates_evaluated"])
        elapsed = float(status["elapsed_seconds"])
        kernel_seconds = float(status["gpu_kernel_seconds"])
        total_evaluated += evaluated
        total_elapsed += elapsed
        total_kernel_seconds += kernel_seconds
        score_histogram[observed] += 1
        if independent["valid"]:
            records.append(index)
        rows.append(
            {
                "template_index": index,
                "phase": status["phase"],
                "generation": int(status["generation"]),
                "candidates_evaluated": evaluated,
                "elapsed_seconds": elapsed,
                "gpu_kernel_seconds": kernel_seconds,
                "best_failing_input_count": observed[0],
                "best_inversion_events": observed[1],
                "best_candidate_sha256": hashlib.sha256(
                    json.dumps(
                        [list(comparator) for comparator in best_network],
                        separators=(",", ":"),
                    ).encode()
                ).hexdigest(),
                "best_candidate_mirror_key": [
                    list(comparator)
                    for comparator in network_key(
                        args.n, best_network, True
                    )
                ],
            }
        )

    result = {
        "n": args.n,
        "length": args.length,
        "source_templates": str(args.templates),
        "source_templates_sha256": file_sha256(args.templates),
        "run_root": str(args.run_root),
        "expected_templates": len(templates),
        "completed_templates": completed,
        "all_complete": completed == len(templates),
        "total_candidates_evaluated": total_evaluated,
        "total_elapsed_seconds": total_elapsed,
        "total_gpu_kernel_seconds": total_kernel_seconds,
        "best_score_histogram": [
            {
                "failing_input_count": score[0],
                "inversion_events": score[1],
                "count": count,
            }
            for score, count in sorted(score_histogram.items())
        ],
        "verified_record_indices": records,
        "templates": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(
        "expected={} completed={} evaluated={} records={} output={}".format(
            len(templates),
            completed,
            total_evaluated,
            len(records),
            args.output,
        )
    )
    return 10 if records else 0


if __name__ == "__main__":
    raise SystemExit(main())
