#!/usr/bin/env python3
"""Merge deduplicated set-Q demonstration datasets by exact state identity."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np


def merge_datasets(paths: list[Path]) -> dict[str, np.ndarray]:
    if not paths:
        raise ValueError("at least one input dataset is required")

    metadata: dict[str, int | np.dtype] = {}
    entries: dict[
        tuple[int, bytes], dict[str, object]
    ] = {}
    loaded_samples = 0
    original_transitions = 0
    minimum_position: int | None = None

    for path in paths:
        with np.load(path) as data:
            required = {"states", "offsets", "actions", "returns", "n"}
            missing = required.difference(data.files)
            if missing:
                raise RuntimeError(
                    f"{path} is missing: {', '.join(sorted(missing))}"
                )
            states = data["states"]
            offsets = data["offsets"]
            actions = data["actions"]
            returns = data["returns"]
            n = int(data["n"][0])
            parent_length = (
                int(data["parent_length"][0])
                if "parent_length" in data.files
                else 0
            )
            if not metadata:
                metadata = {
                    "n": n,
                    "parent_length": parent_length,
                    "state_dtype": states.dtype,
                }
            elif (
                n != metadata["n"]
                or parent_length != metadata["parent_length"]
                or states.dtype != metadata["state_dtype"]
            ):
                raise RuntimeError(
                    f"{path} has incompatible n, parent length, or dtype"
                )

            if len(offsets) != len(actions) + 1:
                raise RuntimeError(f"{path} has inconsistent offsets")
            if len(returns) != len(actions):
                raise RuntimeError(f"{path} has inconsistent returns")
            if int(offsets[0]) != 0 or int(offsets[-1]) != len(states):
                raise RuntimeError(f"{path} has invalid offset bounds")
            action_count = math.comb(n, 2)
            policy_targets = (
                data["policy_targets"]
                if "policy_targets" in data.files
                else None
            )
            if policy_targets is not None and policy_targets.shape != (
                len(actions),
                action_count,
            ):
                raise RuntimeError(
                    f"{path} has incompatible policy targets"
                )

            loaded_samples += len(actions)
            original_transitions += (
                int(data["original_transitions"][0])
                if "original_transitions" in data.files
                else len(actions)
            )
            if "minimum_position" in data.files:
                value = int(data["minimum_position"][0])
                minimum_position = (
                    value
                    if minimum_position is None
                    else min(minimum_position, value)
                )

            for index, (action_value, return_value) in enumerate(
                zip(actions, returns)
            ):
                action = int(action_value)
                target_return = float(return_value)
                if not 0 <= action < action_count:
                    raise RuntimeError(f"{path} has an invalid action")
                if not math.isfinite(target_return):
                    raise RuntimeError(f"{path} has a nonfinite return")
                begin = int(offsets[index])
                end = int(offsets[index + 1])
                state = np.asarray(states[begin:end])
                key = (len(state), state.tobytes())
                if policy_targets is None:
                    acceptable = {action}
                else:
                    acceptable = set(
                        int(value)
                        for value in np.flatnonzero(
                            policy_targets[index]
                        )
                    )
                    acceptable.add(action)
                old = entries.get(key)
                if old is None:
                    entries[key] = {
                        "state": state.copy(),
                        "action": action,
                        "return": target_return,
                        "actions": acceptable,
                    }
                    continue
                old_actions = old["actions"]
                assert isinstance(old_actions, set)
                old_actions.update(acceptable)
                if target_return > float(old["return"]):
                    old["action"] = action
                    old["return"] = target_return

    if not entries:
        raise RuntimeError("input datasets contain no demonstration states")
    ordered = [entries[key] for key in sorted(entries)]
    chunks = [entry["state"] for entry in ordered]
    offsets = [0]
    for state in chunks:
        assert isinstance(state, np.ndarray)
        offsets.append(offsets[-1] + len(state))
    action_count = math.comb(int(metadata["n"]), 2)
    policy_targets = np.zeros(
        (len(ordered), action_count), dtype=np.uint8
    )
    for index, entry in enumerate(ordered):
        acceptable = entry["actions"]
        assert isinstance(acceptable, set)
        policy_targets[index, sorted(acceptable)] = 1

    return {
        "states": np.concatenate(chunks).astype(
            metadata["state_dtype"], copy=False
        ),
        "offsets": np.asarray(offsets, dtype=np.uint64),
        "actions": np.asarray(
            [entry["action"] for entry in ordered], dtype=np.uint16
        ),
        "returns": np.asarray(
            [entry["return"] for entry in ordered], dtype=np.float32
        ),
        "policy_targets": policy_targets,
        "trajectories": np.empty((0, 2), dtype=np.uint32),
        "original_transitions": np.asarray(
            [original_transitions], dtype=np.uint64
        ),
        "deduplicated_states": np.asarray(
            [len(ordered)], dtype=np.uint64
        ),
        "n": np.asarray([metadata["n"]], dtype=np.uint8),
        "parent_length": np.asarray(
            [metadata["parent_length"]], dtype=np.uint16
        ),
        "minimum_position": np.asarray(
            [0 if minimum_position is None else minimum_position],
            dtype=np.uint16,
        ),
        "loaded_samples": np.asarray(
            [loaded_samples], dtype=np.uint64
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("inputs", nargs="+", type=Path)
    args = parser.parse_args()
    merged = merge_datasets(args.inputs)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez(stream, **merged)
    temporary.replace(args.output)
    print(
        "inputs={} loaded_samples={} unique_states={} "
        "original_transitions={} state_tokens={} output={}".format(
            len(args.inputs),
            int(merged["loaded_samples"][0]),
            len(merged["actions"]),
            int(merged["original_transitions"][0]),
            len(merged["states"]),
            args.output,
        ),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
