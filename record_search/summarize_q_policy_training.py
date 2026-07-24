#!/usr/bin/env python3
"""Create a compact, hashed manifest for validated Q-policy training."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np


BASELINE_PATTERN = re.compile(
    r"epoch=(?P<epoch>\d+) "
    r"baseline_validation_loss=(?P<loss>[0-9.]+) "
    r"baseline_validation_demonstration_accuracy=(?P<demo>[0-9.]+) "
    r"baseline_validation_acceptable_action_accuracy=(?P<acceptable>[0-9.]+)"
)
VALIDATION_PATTERN = re.compile(
    r"epoch=(?P<epoch>\d+) "
    r"validation_loss=(?P<loss>[0-9.]+) "
    r"validation_demonstration_accuracy=(?P<demo>[0-9.]+) "
    r"validation_acceptable_action_accuracy=(?P<acceptable>[0-9.]+)"
)
SPLIT_PATTERN = re.compile(
    r"training_samples=(?P<training>\d+) "
    r"validation_samples=(?P<validation>\d+)"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def metric_row(match: re.Match[str]) -> dict:
    return {
        "epoch": int(match.group("epoch")),
        "loss": float(match.group("loss")),
        "demonstration_accuracy": float(match.group("demo")),
        "acceptable_action_accuracy": float(match.group("acceptable")),
    }


def parse_training_log(text: str) -> dict:
    split_match = SPLIT_PATTERN.search(text)
    baseline_match = BASELINE_PATTERN.search(text)
    validation_matches = list(VALIDATION_PATTERN.finditer(text))
    if split_match is None or baseline_match is None:
        raise RuntimeError("training log is missing split or baseline metrics")
    if not validation_matches:
        raise RuntimeError("training log contains no validation epochs")
    baseline = metric_row(baseline_match)
    validations = [metric_row(match) for match in validation_matches]
    selected = max(
        validations,
        key=lambda row: (
            row["acceptable_action_accuracy"],
            -row["loss"],
        ),
    )
    return {
        "training_samples": int(split_match.group("training")),
        "validation_samples": int(split_match.group("validation")),
        "baseline": baseline,
        "validation_epochs": validations,
        "selected": selected,
        "acceptable_accuracy_absolute_gain": round(
            selected["acceptable_action_accuracy"]
            - baseline["acceptable_action_accuracy"],
            6,
        ),
        "acceptable_accuracy_relative_gain": round(
            selected["acceptable_action_accuracy"]
            / baseline["acceptable_action_accuracy"]
            - 1,
            6,
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--source-checkpoint", type=Path)
    args = parser.parse_args()

    metrics = parse_training_log(args.log.read_text())
    dataset = np.load(args.dataset, mmap_mode="r")
    report = {
        "log": str(args.log),
        "log_sha256": file_sha256(args.log),
        "dataset": str(args.dataset),
        "dataset_sha256": file_sha256(args.dataset),
        "dataset_bytes": args.dataset.stat().st_size,
        "n": int(dataset["n"][0]),
        "parent_length": int(dataset["parent_length"][0]),
        "minimum_position": int(dataset["minimum_position"][0]),
        "original_transitions": int(dataset["original_transitions"][0]),
        "deduplicated_states": int(dataset["deduplicated_states"][0]),
        "state_tokens": int(len(dataset["states"])),
        "selected_checkpoint": str(args.checkpoint),
        "selected_checkpoint_sha256": file_sha256(args.checkpoint),
        "selected_checkpoint_bytes": args.checkpoint.stat().st_size,
        **metrics,
    }
    if args.source_checkpoint is not None:
        report.update(
            {
                "source_checkpoint": str(args.source_checkpoint),
                "source_checkpoint_sha256": file_sha256(
                    args.source_checkpoint
                ),
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "states={} selected_epoch={} acceptable_gain={:.4f} output={}".format(
            report["deduplicated_states"],
            report["selected"]["epoch"],
            report["acceptable_accuracy_absolute_gain"],
            args.output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
