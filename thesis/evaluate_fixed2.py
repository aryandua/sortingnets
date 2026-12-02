#!/usr/bin/env python3
"""
Evaluate a trained DQN by fixing the first two comparators and letting it finish.

Setup:
- Load checkpoint n=14 from path (default: n14_chkpts_51run/checkpoint_ep70000.pt)
- For all first-two comparator pairs C0, C1 (i<j):
  - Apply C0, C1
  - Let the model act greedily to finish, up to a total of 100 comparators
  - Record success, total comparators, and reward
- Save raw results (JSONL) and a summary (JSON) under eval_results/
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import List, Tuple, Dict, Any

import numpy as np
import torch

from play_with_model import ModelPlayer


@dataclass
class TrialResult:
	# prefix comparators
	c0: Tuple[int, int]
	c1: Tuple[int, int]
	# outcomes
	solved: bool
	num_actions: int
	reward: float

	def to_dict(self) -> Dict[str, Any]:
		return {
			"c0": list(self.c0),
			"c1": list(self.c1),
			"solved": self.solved,
			"num_actions": self.num_actions,
			"reward": float(self.reward),
		}


def parse_args() -> argparse.Namespace:
	parser = argparse.ArgumentParser(description="Evaluate DQN with fixed two-comparator prefixes")
	parser.add_argument(
		"--checkpoint",
		type=str,
		default="n14_chkpts_51run/checkpoint_ep70000.pt",
		help="Path to checkpoint .pt file",
	)
	parser.add_argument(
		"--max_total_comparators",
		type=int,
		default=100,
		help="Maximum total comparators allowed (including the fixed two)",
	)
	parser.add_argument(
		"--device",
		type=str,
		default="auto",
		choices=["auto", "cpu", "cuda"],
		help="Device to use",
	)
	parser.add_argument(
		"--output_dir",
		type=str,
		default="eval_results/n14_ep70000_fixed2",
		help="Directory to write results",
	)
	parser.add_argument(
		"--dry_run",
		action="store_true",
		help="Run a small subset for quick validation",
	)
	return parser.parse_args()


def select_greedy_action(player: ModelPlayer, state: torch.Tensor) -> int:
	# State length is number of tokens (2^n for current n)
	state_np = state.cpu().numpy() if isinstance(state, torch.Tensor) else state
	state_length = len(state_np)
	q_values = player.get_q_values(state, torch.tensor([state_length], device=player.model.linear_proj.weight.device))
	return int(np.argmax(q_values))


def step_with_prefix_and_finish(
	player: ModelPlayer,
	c0: Tuple[int, int],
	c1: Tuple[int, int],
	max_total_comparators: int,
) -> TrialResult:
	env = player.env
	state, _ = env.reset()

	actions_taken: List[Tuple[int, int]] = []
	total_reward = 0.0
	done = False

	# Apply fixed two comparators
	for pair in (c0, c1):
		try:
			idx = env.action_pairs.index(pair)
		except ValueError:
			# Should not happen; env.action_pairs contains all i<j pairs
			return TrialResult(c0, c1, False, 0, -1e9)
		state, reward, done = env.step(idx)
		actions_taken.append(pair)
		total_reward += float(reward)
		if done:
			return TrialResult(c0, c1, True, len(actions_taken), total_reward)

	# Continue greedily up to max_total_comparators
	while not done and len(actions_taken) < max_total_comparators:
		action_idx = select_greedy_action(player, state)
		state, reward, done = env.step(action_idx)
		actions_taken.append(env.action_pairs[action_idx])
		total_reward += float(reward)

	return TrialResult(c0, c1, done, len(actions_taken), total_reward)


def main() -> None:
	args = parse_args()
	device = (
		("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
	)

	ckpt_path = Path(args.checkpoint).expanduser().resolve()
	if not ckpt_path.exists():
		print(f"Checkpoint not found: {ckpt_path}", file=sys.stderr)
		sys.exit(1)

	output_dir = Path(args.output_dir).expanduser().resolve()
	output_dir.mkdir(parents=True, exist_ok=True)
	raw_path = output_dir / "raw_results.jsonl"
	summary_path = output_dir / "summary.json"

	print(f"Loading model from: {ckpt_path}")
	player = ModelPlayer(str(ckpt_path), device=device)
	n = player.n
	if n != 14:
		print(f"Warning: checkpoint visible_n={n}, expected 14", file=sys.stderr)

	pairs: List[Tuple[int, int]] = player.env.action_pairs  # i<j for current n

	# Enumerate all (c0, c1) prefixes; allow repeated comparator if present twice
	all_prefixes = [(pairs[i0], pairs[i1]) for i0 in range(len(pairs)) for i1 in range(len(pairs))]
	if args.dry_run:
		all_prefixes = all_prefixes[:100]  # quick validation subset

	results: List[TrialResult] = []
	start = perf_counter()
	with raw_path.open("w") as f_out:
		for k, (c0, c1) in enumerate(all_prefixes, 1):
			res = step_with_prefix_and_finish(player, c0, c1, args.max_total_comparators)
			results.append(res)
			f_out.write(json.dumps(res.to_dict()) + "\n")
			if k % 200 == 0 or k == len(all_prefixes):
				elapsed = perf_counter() - start
				print(
					f"[{k}/{len(all_prefixes)}] "
					f"solved={sum(r.solved for r in results)} "
					f"avg_len={mean([r.num_actions for r in results]):.2f} "
					f"elapsed={elapsed/60:.1f}m",
					flush=True,
				)

	# Aggregate summary
	total = len(results)
	solved = [r for r in results if r.solved]
	unsolved = [r for r in results if not r.solved]

	summary: Dict[str, Any] = {
		"n": n,
		"checkpoint": str(ckpt_path),
		"max_total_comparators": args.max_total_comparators,
		"num_trials": total,
		"num_solved": len(solved),
		"num_unsolved": len(unsolved),
		"success_rate": (len(solved) / total) if total else 0.0,
	}

	if solved:
		lengths = [r.num_actions for r in solved]
		summary.update(
			{
				"solved_best_length": int(min(lengths)),
				"solved_worst_length": int(max(lengths)),
				"solved_mean_length": float(mean(lengths)),
			}
		)

	# Save summary
	with summary_path.open("w") as f:
		json.dump(summary, f, indent=2)

	# Print a concise report
	print("\nEvaluation complete.")
	print(f"- Trials:        {total}")
	print(f"- Solved:        {len(solved)}  ({summary['success_rate']*100:.2f}%)")
	if solved:
		print(
			f"- Solved lengths: min={summary['solved_best_length']}, "
			f"mean={summary['solved_mean_length']:.2f}, "
			f"max={summary['solved_worst_length']}"
		)
	print(f"- Raw results:   {raw_path}")
	print(f"- Summary:       {summary_path}")


if __name__ == "__main__":
	main()


