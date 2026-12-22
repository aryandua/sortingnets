#!/usr/bin/env python3
"""Widen Q-guided repair templates with additional ranked positions."""

from __future__ import annotations

import argparse
import hashlib
import json
from copy import deepcopy
from pathlib import Path
from typing import Any


def widen_templates(
    templates: list[dict[str, Any]],
    position_count: int,
    rank_field: str = "ranked_q_positions",
    compact: bool = False,
) -> list[dict[str, Any]]:
    if not templates:
        raise ValueError("template corpus must be a nonempty list")
    if position_count < 1:
        raise ValueError("position count must be positive")

    widened = []
    for index, source in enumerate(templates):
        length = int(source["length"])
        actions = source["actions"]
        if len(actions) != length:
            raise ValueError(
                f"template {index} has inconsistent length and actions"
            )
        current = [int(value) for value in source["mutable_positions"]]
        ranked = [int(value) for value in source[rank_field]]
        if len(set(current)) != len(current) or not current:
            raise ValueError(
                f"template {index} has invalid mutable positions"
            )
        if len(set(ranked)) != len(ranked):
            raise ValueError(
                f"template {index} has duplicate ranked positions"
            )
        if any(not 0 <= value < length for value in current + ranked):
            raise ValueError(
                f"template {index} has a position outside the network"
            )
        if position_count < len(current):
            raise ValueError(
                f"position count would narrow template {index}"
            )

        selected = set(current)
        for position in ranked:
            if len(selected) >= position_count:
                break
            selected.add(position)
        if len(selected) != position_count:
            raise ValueError(
                f"template {index} has only {len(selected)} ranked positions"
            )

        item = deepcopy(source)
        item["mutable_positions"] = sorted(selected)
        item["widened_from_position_count"] = len(current)
        item["widened_rank_field"] = rank_field
        if compact:
            item.pop("pool_file", None)
            item.pop("q_action_pools", None)
            item["widened_compact"] = True
        widened.append(item)
    return widened


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--positions", type=int, required=True)
    parser.add_argument(
        "--rank-field", default="ranked_q_positions"
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="omit action-pool details unused by symbolic SAT repair",
    )
    args = parser.parse_args()

    source_bytes = args.source.read_bytes()
    templates = json.loads(source_bytes)
    if not isinstance(templates, list):
        raise RuntimeError("template corpus must be a list")
    widened = widen_templates(
        templates, args.positions, args.rank_field, args.compact
    )
    source_sha256 = hashlib.sha256(source_bytes).hexdigest()
    for item in widened:
        item["widened_source_corpus_sha256"] = source_sha256

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_name(args.output.name + ".tmp")
    temporary.write_text(json.dumps(widened, indent=2) + "\n")
    temporary.replace(args.output)
    print(
        "templates={} positions={} rank_field={} output={}".format(
            len(widened),
            args.positions,
            args.rank_field,
            args.output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
