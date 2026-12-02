#!/usr/bin/env python3
"""
Collect unique networks of a given size by re-simulating from raw_results.jsonl.

- Loads checkpoint via ModelPlayer
- Reads raw JSONL results produced by evaluate_fixed2.py
- Filters to solved entries with the requested num_actions (default 51)
- For each matching (c0,c1), re-runs the agent to reconstruct the full sequence
- Deduplicates networks by exact comparator sequence
- Writes results to JSON and TXT for inspection
"""
from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from play_with_model import ModelPlayer


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Collect unique networks by length")
	parser.add_argument(
		"--checkpoint",
		type=str,
		required=True,
		help="Path to model checkpoint (.pt)",
	)
	parser.add_argument(
		"--raw",
		type=str,
		required=True,
		help="Path to raw_results.jsonl from evaluate_fixed2.py",
	)
	parser.add_argument(
		"--length",
		type=int,
		default=51,
		help="Target network length (num_actions) to collect",
	)
	parser.add_argument(
		"--output_dir",
		type=str,
		required=True,
		help="Directory to write outputs (JSON/TXT)",
	)
	return parser.parse_args()


def load_raw(path: Path) -> List[Dict[str, Any]]:
	entries: List[Dict[str, Any]] = []
	with path.open("r") as f:
		for line in f:
			line = line.strip()
			if not line:
				continue
			entries.append(json.loads(line))
	return entries


def main() -> None:
	args = parse_args()
	ckpt_path = Path(args.checkpoint).expanduser().resolve()
	raw_path = Path(args.raw).expanduser().resolve()
	out_dir = Path(args.output_dir).expanduser().resolve()
	out_dir.mkdir(parents=True, exist_ok=True)

	json_out = out_dir / f"unique_networks_len{args.length}.json"
	txt_out = out_dir / f"unique_networks_len{args.length}.txt"

	print(f"Loading checkpoint: {ckpt_path}")
	player = ModelPlayer(str(ckpt_path))

	print(f"Reading raw results: {raw_path}")
	entries = load_raw(raw_path)
	target = [(tuple(e["c0"]), tuple(e["c1"])) for e in entries if e.get("solved") and e.get("num_actions") == args.length]
	print(f"Total entries: {len(entries)} | Matching solved length {args.length}: {len(target)}")

	unique_map: Dict[Tuple[Tuple[int, int], ...], Dict[str, Any]] = {}
	freq_map: defaultdict[Tuple[Tuple[int, int], ...], int] = defaultdict(int)

	for idx, (c0, c1) in enumerate(target, 1):
		actions, reward, done = player.given_start_actions([tuple(c0), tuple(c1)])
		if not done or len(actions) != args.length:
			# Skip mismatches to be safe
			continue
		seq_key: Tuple[Tuple[int, int], ...] = tuple((int(a), int(b)) for a, b in actions)
		freq_map[seq_key] += 1
		if seq_key not in unique_map:
			unique_map[seq_key] = {
				"length": args.length,
				"actions": [[int(a), int(b)] for a, b in actions],
				"example_prefix": [list(c0), list(c1)],
				"reward": float(reward),
			}
		if idx % 200 == 0:
			print(f"Processed {idx}/{len(target)} | Unique so far: {len(unique_map)}")

	# Attach counts and serialize
	unique_list: List[Dict[str, Any]] = []
	for i, (seq, meta) in enumerate(unique_map.items(), 1):
		meta = dict(meta)
		meta["id"] = i
		meta["count"] = int(freq_map[seq])
		unique_list.append(meta)

	unique_list.sort(key=lambda x: (-x["count"], x["actions"]))

	with json_out.open("w") as f:
		json.dump(unique_list, f, indent=2)
	print(f"Wrote JSON: {json_out}")

	with txt_out.open("w") as f:
		f.write(f"Unique networks of length {args.length}: {len(unique_list)}\n\n")
		for u in unique_list:
			f.write(f"ID {u['id']} | count={u['count']} | reward={u['reward']}\n")
			for k, (a, b) in enumerate(u["actions"], 1):
				f.write(f"{k:3d}. ({a:2d}, {b:2d})\n")
			f.write("\n")
	print(f"Wrote TXT: {txt_out}")

	# Also print a brief console summary
	print(f"Unique {args.length}-comparator networks: {len(unique_list)}")
	if unique_list:
		print(f"Top network occurrence: {unique_list[0]['count']}")


if __name__ == "__main__":
	main()


