#!/usr/bin/env python3
"""
Compute depth (parallel layers) for networks listed in unique_networks_len*.json.
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import List, Dict, Any, Tuple


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Compute depth for networks in JSON")
	parser.add_argument(
		"--input",
		type=str,
		required=True,
		help="Path to unique_networks_len*.json",
	)
	parser.add_argument(
		"--output",
		type=str,
		required=True,
		help="Path to write updated JSON with depths",
	)
	parser.add_argument(
		"--summary",
		type=str,
		required=True,
		help="Path to write a brief text summary",
	)
	return parser.parse_args()


def compute_depth(actions: List[List[int]]) -> int:
	layers: List[set[int]] = []
	for a, b in actions:
		placed = False
		for used in layers:
			if a not in used and b not in used:
				used.add(a)
				used.add(b)
				placed = True
				break
		if not placed:
			layers.append({a, b})
	return len(layers)


def main() -> None:
	args = parse_args()
	in_path = Path(args.input).expanduser().resolve()
	out_path = Path(args.output).expanduser().resolve()
	sum_path = Path(args.summary).expanduser().resolve()
	out_path.parent.mkdir(parents=True, exist_ok=True)
	sum_path.parent.mkdir(parents=True, exist_ok=True)

	with in_path.open("r") as f:
		data: List[Dict[str, Any]] = json.load(f)

	for entry in data:
		actions: List[List[int]] = entry["actions"]
		entry["depth"] = compute_depth(actions)

	with out_path.open("w") as f:
		json.dump(data, f, indent=2)

	depths = [d["depth"] for d in data]
	counter = Counter(depths)
	min_d = min(depths)
	max_d = max(depths)
	mean_d = sum(depths) / len(depths) if depths else 0.0

	with sum_path.open("w") as f:
		f.write(f"Networks: {len(data)}\n")
		f.write(f"Depth min/mean/max: {min_d} / {mean_d:.2f} / {max_d}\n")
		f.write("Depth counts:\n")
		for d in sorted(counter):
			f.write(f"  {d}: {counter[d]}\n")

	print(f"Wrote depths JSON: {out_path}")
	print(f"Wrote summary: {sum_path}")


if __name__ == "__main__":
	main()


