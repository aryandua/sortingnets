#!/usr/bin/env python3
"""Evaluate and optionally promote a Q checkpoint on cached demonstrations."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import torch

from q_policy_search import evaluate_policy, load_model


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n"
    )
    temporary.replace(path)


def link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(
        f".{destination.name}.{os.getpid()}.tmp"
    )
    try:
        temporary.unlink(missing_ok=True)
        try:
            os.link(source, temporary)
        except OSError:
            shutil.copyfile(source, temporary)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--minimum-position", type=int)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--policy-weight", type=float, default=1.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--promote-to",
        type=Path,
        help=(
            "atomically retain the checkpoint when acceptable-action "
            "accuracy, then negative loss, improves"
        ),
    )
    args = parser.parse_args()
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be positive")
    if args.minimum_position is not None and args.minimum_position < 0:
        raise SystemExit("--minimum-position must be nonnegative")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    snapshot = args.checkpoint.with_name(
        f".{args.checkpoint.name}.{os.getpid()}.validation"
    )
    try:
        snapshot.unlink(missing_ok=True)
        try:
            os.link(args.checkpoint, snapshot)
        except OSError:
            shutil.copyfile(args.checkpoint, snapshot)

        with np.load(args.dataset) as data:
            required = {"states", "offsets", "actions", "returns"}
            missing = required.difference(data.files)
            if missing:
                raise RuntimeError(
                    "demonstration dataset is missing: "
                    + ", ".join(sorted(missing))
                )
            states = data["states"]
            offsets = data["offsets"]
            actions = data["actions"]
            returns = data["returns"]
            policy_targets = (
                data["policy_targets"]
                if "policy_targets" in data.files
                else None
            )
            indices = np.arange(len(actions), dtype=np.int64)
            parent_length = (
                int(data["parent_length"][0])
                if "parent_length" in data.files
                else None
            )
            if args.minimum_position is not None:
                if parent_length is None:
                    raise RuntimeError(
                        "minimum-position filtering requires parent_length"
                    )
                positions = parent_length + returns.astype(
                    np.int64, copy=False
                )
                indices = np.flatnonzero(
                    positions >= args.minimum_position
                )
            if not len(indices):
                raise RuntimeError("checkpoint evaluation selected no states")

            device = torch.device(args.device)
            model, metadata = load_model(snapshot, device)
            metrics = evaluate_policy(
                model,
                states,
                offsets,
                actions,
                returns,
                policy_targets,
                indices,
                args.batch_size,
                args.policy_weight,
                device,
            )

        key = [
            float(metrics["acceptable_action_accuracy"]),
            -float(metrics["loss"]),
        ]
        result = {
            "checkpoint": str(args.checkpoint),
            "checkpoint_sha256": sha256_file(snapshot),
            "dataset": str(args.dataset),
            "minimum_position": args.minimum_position,
            "samples": int(len(indices)),
            "dqn_episode": metadata.get("dqn_episode"),
            "dqn_updates": metadata.get("dqn_updates"),
            "metrics": {name: float(value) for name, value in metrics.items()},
            "promotion_key": key,
            "promoted": False,
        }
        if args.promote_to is not None:
            promotion_report = args.promote_to.with_suffix(
                args.promote_to.suffix + ".metrics.json"
            )
            previous_key = None
            if promotion_report.exists():
                previous = json.loads(promotion_report.read_text())
                previous_key = previous.get("promotion_key")
            if previous_key is None or tuple(key) > tuple(previous_key):
                link_or_copy(snapshot, args.promote_to)
                result["promoted"] = True
                result["promoted_checkpoint"] = str(args.promote_to)
                atomic_json(promotion_report, result)

        atomic_json(args.report, result)
        print(
            "checkpoint={} episode={} samples={} loss={:.6f} "
            "demonstration_accuracy={:.4f} "
            "acceptable_action_accuracy={:.4f} promoted={}".format(
                args.checkpoint,
                result["dqn_episode"],
                result["samples"],
                metrics["loss"],
                metrics["demonstration_accuracy"],
                metrics["acceptable_action_accuracy"],
                result["promoted"],
            ),
            flush=True,
        )
    finally:
        snapshot.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
