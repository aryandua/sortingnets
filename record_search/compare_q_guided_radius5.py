#!/usr/bin/env python3
"""Count exact-neighborhood overlap between Q-guided radius-five corpora."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from compare_q_guided_radius3 import compare


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    report = compare(args.left, args.right, radius=5)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        "templates={} left={} right={} overlap={} union={} "
        "right_only={} output={}".format(
            report["templates"],
            report["left_combinations"],
            report["right_combinations"],
            report["overlap_combinations"],
            report["union_combinations"],
            report["right_only_combinations"],
            args.output,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
