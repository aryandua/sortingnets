#!/usr/bin/env python3
"""
Run the model with a fixed prefix of comparators and let it complete the network.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import sys
sys.path.append(str(Path(__file__).resolve().parents[1]))
from play_with_model import ModelPlayer


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Complete network given a fixed prefix")
	parser.add_argument(
		"--checkpoint",
		type=str,
		default="n14_chkpts_51run/checkpoint_ep70000.pt",
		help="Path to checkpoint",
	)
	parser.add_argument(
		"--output_dir",
		type=str,
		default="eval_results/prefix_7_adjacent",
		help="Directory to write outputs",
	)
	parser.add_argument(
		"--prefix",
		type=str,
		default="[[0,1],[2,3],[4,5],[6,7],[8,9],[10,11],[12,13]]",
		help='JSON list of comparator pairs, e.g. [[0,1],[2,3],...]',
	)
	return parser.parse_args()


def compute_depth(actions: List[Tuple[int, int]]) -> int:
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
	ckpt = Path(args.checkpoint).expanduser().resolve()
	out_dir = Path(args.output_dir).expanduser().resolve()
	out_dir.mkdir(parents=True, exist_ok=True)

	player = ModelPlayer(str(ckpt))

	prefix = json.loads(args.prefix)
	prefix_pairs: List[Tuple[int, int]] = [(int(a), int(b)) for a, b in prefix]

	actions, reward, done = player.given_start_actions(prefix_pairs)
	depth = compute_depth(actions)

	result = {
		"checkpoint": str(ckpt),
		"n": player.n,
		"prefix": prefix,
		"completed": done,
		"num_actions": len(actions),
		"depth": depth,
		"reward": float(reward),
		"actions": [[int(a), int(b)] for a, b in actions],
	}

	json_out = out_dir / "completed_prefix_run.json"
	txt_out = out_dir / "completed_prefix_run.txt"
	with json_out.open("w") as f:
		json.dump(result, f, indent=2)
	with txt_out.open("w") as f:
		f.write(f"n={player.n}\n")
		f.write(f"prefix={prefix}\n")
		f.write(f"completed={done}\n")
		f.write(f"num_actions={len(actions)}\n")
		f.write(f"depth={depth}\n")
		f.write(f"reward={reward}\n\n")
		for i, (a, b) in enumerate(actions, 1):
			f.write(f"{i:3d}. ({a:2d}, {b:2d})\n")

	print(f"Wrote: {json_out}")
	print(f"Wrote: {txt_out}")


if __name__ == "__main__":
	main()


