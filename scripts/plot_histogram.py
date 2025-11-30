#!/usr/bin/env python3
"""
Plot histogram of network sizes (num_actions) from evaluate_fixed2 raw JSONL.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Dict, Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from plot_style import setup_plot_style, COLORS

# Apply consistent styling
setup_plot_style()


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Plot histogram of network sizes (num_actions)")
	parser.add_argument(
		"--input",
		type=str,
		required=True,
		help="Path to raw_results.jsonl produced by evaluate_fixed2.py",
	)
	parser.add_argument(
		"--output",
		type=str,
		required=True,
		help="Output image path (e.g., hist_num_actions.png)",
	)
	parser.add_argument(
		"--solved_only",
		action="store_true",
		help="Use only solved trials for histogram",
	)
	return parser.parse_args()


def load_results(path: Path) -> List[Dict[str, Any]]:
	results: List[Dict[str, Any]] = []
	with path.open("r") as f:
		for line in f:
			line = line.strip()
			if not line:
				continue
			results.append(json.loads(line))
	return results


def main() -> None:
	args = parse_args()
	in_path = Path(args.input).expanduser().resolve()
	out_path = Path(args.output).expanduser().resolve()
	out_path.parent.mkdir(parents=True, exist_ok=True)

	results = load_results(in_path)
	if not results:
		raise SystemExit(f"No data in {in_path}")

	total = len(results)
	solved = [r for r in results if r.get("solved")]
	unsolved = [r for r in results if not r.get("solved")]

	if args.solved_only and not solved:
		raise SystemExit("No solved trials to plot with --solved_only")

	data = [r["num_actions"] for r in (solved if args.solved_only else results)]

	min_len = min(data)
	max_len = max(data)
	bins = list(range(min_len, max_len + 2))  # inclusive integer bins

	plt.figure(figsize=(10, 6), dpi=120)
	# Draw histogram and capture counts and bar patches
	counts, bin_edges, patches = plt.hist(
		data,
		bins=bins,
		align="left",
		rwidth=0.9,
		color=COLORS[0],
		edgecolor="black",
	)
	# Set ticks to every integer bar position
	plt.xticks(bin_edges[:-1], [str(int(b)) for b in bin_edges[:-1]])
	# Add count labels above each bar
	if len(patches) == len(counts):
		ymax = max(counts) if len(counts) else 0
		if ymax > 0:
			plt.ylim(0, ymax * 1.15)
		for rect, cnt in zip(patches, counts):
			if cnt <= 0:
				continue
			x = rect.get_x() + rect.get_width() / 2.0
			y = rect.get_height()
			plt.text(x, y, f"{int(cnt)}", ha="center", va="bottom", fontsize=8)
	plt.xlabel("Number of comparators (num_actions)")
	plt.ylabel("Count")
	title = "Histogram of Network Sizes (num_actions)"
	sub = f"Trials={total}, Solved={len(solved)} ({(len(solved)/total)*100:.2f}%)"
	if args.solved_only:
		title += " [Solved Only]"
	plt.title(f"{title}\n{sub}")
	plt.grid(axis="y", linestyle="--", alpha=0.4)
	plt.tight_layout()
	plt.savefig(out_path)
	print(f"Saved histogram to {out_path}")


if __name__ == "__main__":
	main()


