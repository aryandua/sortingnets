#!/usr/bin/env python3
"""Validate and consolidate one SAT/CEGIS report per template."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path)
    parser.add_argument("report_dir", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    corpus_bytes = args.corpus.read_bytes()
    templates = json.loads(corpus_bytes)
    if not isinstance(templates, list) or not templates:
        raise RuntimeError("template corpus must be a nonempty list")

    reports_by_index = {}
    for path in sorted(args.report_dir.glob("*.json")):
        report = json.loads(path.read_text())
        index = int(report["network_index"])
        if index in reports_by_index:
            raise RuntimeError(f"duplicate report for template {index}")
        reports_by_index[index] = report
    expected = set(range(len(templates)))
    actual = set(reports_by_index)
    if actual != expected:
        missing = sorted(expected - actual)
        extra = sorted(actual - expected)
        raise RuntimeError(
            f"incomplete report set: missing={missing[:20]} "
            f"extra={extra[:20]}"
        )
    reports = [reports_by_index[index] for index in range(len(templates))]

    n_values = {int(template["n"]) for template in templates}
    length_values = {int(template["length"]) for template in templates}
    methods = {str(report["method"]) for report in reports}
    if len(n_values) != 1 or len(length_values) != 1:
        raise RuntimeError("template corpus mixes n or target lengths")
    if len(methods) != 1:
        raise RuntimeError("reports mix SAT methods")
    for index, (template, report) in enumerate(zip(templates, reports)):
        if int(report["network_index"]) != index:
            raise RuntimeError(f"misordered report at template {index}")
        if int(report["n"]) != int(template["n"]):
            raise RuntimeError(f"n mismatch at template {index}")
        if int(report["length"]) != int(template["length"]):
            raise RuntimeError(f"length mismatch at template {index}")
        if list(report["mutable_positions"]) != list(
            template["mutable_positions"]
        ):
            raise RuntimeError(
                f"mutable-position mismatch at template {index}"
            )

    results = Counter(str(report["result"]) for report in reports)
    if len(results) == 1 and results.get("unsat") == len(reports):
        overall_result = "all_unsat"
    elif results.get("sat", 0) or results.get("valid", 0):
        overall_result = "contains_sat"
    else:
        overall_result = "mixed"

    group_field = (
        "prefix_length"
        if all("prefix_length" in template for template in templates)
        else "symbolic_comparators"
    )
    if group_field == "prefix_length":
        group_values = [
            int(template["prefix_length"]) for template in templates
        ]
    else:
        group_values = [
            len(template["mutable_positions"]) for template in templates
        ]
    group_counts = {
        str(key): value
        for key, value in sorted(Counter(group_values).items())
    }

    source_hashes = set()
    for template in templates:
        for key in (
            "source_candidate_sha256",
            "parent_candidate_sha256",
        ):
            if key in template:
                source_hashes.add(str(template[key]))
        source_hashes.update(
            str(value)
            for value in template.get("source_candidate_sha256s", [])
        )

    output = {
        "n": next(iter(n_values)),
        "target_length": next(iter(length_values)),
        "result": overall_result,
        "result_counts": dict(sorted(results.items())),
        "method": next(iter(methods)),
        "templates": len(templates),
        "source_networks": len(source_hashes),
        "group_field": group_field,
        "group_counts": group_counts,
        "total_iterations": sum(
            int(report["iterations"]) for report in reports
        ),
        "maximum_constrained_inputs": max(
            int(report["constrained_input_count"]) for report in reports
        ),
        "corpus_sha256": hashlib.sha256(corpus_bytes).hexdigest(),
        "reports": reports,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(
        f"templates={len(templates)} result={overall_result} "
        f"groups={group_counts} output={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
