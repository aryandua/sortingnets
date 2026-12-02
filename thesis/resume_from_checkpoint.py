#!/usr/bin/env python3
"""
Resume DQN training from an existing checkpoint while forcing a fresh
epsilon schedule (e.g. a higher starting epsilon for renewed exploration).

Example:
    python3 scripts/resume_from_checkpoint.py \
        --checkpoint checkpoints_n14/exp01/checkpoint_ep4000.pt \
        --episodes 5000 \
        --restart-epsilon 0.9 \
        --output-dir checkpoints_n14/exp01_resume
"""

from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
from typing import List, Tuple

import torch

from deepq_n import MLPQNetwork
from sorting_network_env import SortingNetwork
from trainer import train_dqn


def _infer_model_shape(state_dict: dict, explicit_n: int | None) -> Tuple[int, int, int, List[int]]:
    if "embedding.weight" not in state_dict or "linear_proj.weight" not in state_dict:
        raise ValueError("Checkpoint is missing expected embedding/linear weights.")

    embedding_weight = state_dict["embedding.weight"]
    vocab_size, embed_dim = embedding_weight.shape
    state_size = vocab_size - 1  # minus pad token

    if explicit_n is not None:
        n = explicit_n
    else:
        n = int(round(math.log2(state_size)))
        if (1 << n) != state_size:
            raise ValueError(
                "Unable to infer visible_n from checkpoint. "
                "Please pass --visible-n explicitly."
            )

    action_space = state_dict["linear_proj.weight"].shape[0]

    layer_keys = sorted(
        k for k in state_dict.keys() if k.startswith("mlp.") and k.endswith(".weight")
    )
    hidden_dims = [int(state_dict[k].shape[0]) for k in layer_keys]

    return n, action_space, embed_dim, hidden_dims


def _build_model(
    state_dict: dict,
    n: int,
    action_space: int,
    embed_dim: int,
    hidden_dims: List[int],
    device: torch.device,
) -> MLPQNetwork:
    model = MLPQNetwork(
        n=n,
        action_space=action_space,
        embed_dim=embed_dim,
        mlp_layers=len(hidden_dims),
        hidden_dims=hidden_dims if hidden_dims else None,
    ).to(device)
    model.load_state_dict(state_dict)
    return model


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Resume training from a checkpoint with a new epsilon schedule."
    )
    parser.add_argument("--checkpoint", required=True, help="Path to the .pt checkpoint.")
    parser.add_argument(
        "--output-dir",
        default="checkpoints_resumed",
        help="Directory to store new checkpoints.",
    )
    parser.add_argument("--episodes", type=int, default=3000, help="Episodes to run.")
    parser.add_argument(
        "--max-steps",
        type=int,
        default=256,
        dest="max_steps_per_episode",
        help="Max steps per episode.",
    )
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--buffer-capacity", type=int, default=200_000)
    parser.add_argument(
        "--restart-epsilon",
        type=float,
        default=0.9,
        help="New starting epsilon for resumed run.",
    )
    parser.add_argument("--end-epsilon", type=float, default=0.05)
    parser.add_argument("--epsilon-decay-steps", type=int, default=200_000)
    parser.add_argument("--target-update-freq", type=int, default=2000)
    parser.add_argument("--min-buffer-size", type=int, default=0)
    parser.add_argument("--save-freq", type=int, default=2000)
    parser.add_argument(
        "--device",
        default="auto",
        help="cuda, cpu, or auto (auto-detect).",
    )
    parser.add_argument(
        "--visible-n",
        type=int,
        default=None,
        help="Override visible_n if it cannot be inferred.",
    )
    parser.add_argument(
        "--dense-reward",
        action="store_true",
        help="Enable dense reward mode for the environment.",
    )
    parser.add_argument("--dense-reward-weight", type=float, default=1.0)
    parser.add_argument(
        "--reset-target",
        action="store_true",
        help="Ignore stored target net weights and copy from qnet instead.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    device = (
        torch.device(args.device)
        if args.device != "auto"
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    print(f"🔁 Resuming from checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    if "qnet_state_dict" not in ckpt:
        raise KeyError("Checkpoint must contain 'qnet_state_dict'.")

    assumed_n = ckpt.get("assumed_n")
    n, action_space, embed_dim, hidden_dims = _infer_model_shape(
        ckpt["qnet_state_dict"], args.visible_n or assumed_n
    )
    print(f"  • visible_n: {n}")
    print(f"  • action space: {action_space}")
    print(f"  • embed dim: {embed_dim}")
    if hidden_dims:
        print(f"  • hidden dims: {hidden_dims}")
    else:
        print("  • hidden dims: none (linear head only)")

    qnet = _build_model(ckpt["qnet_state_dict"], n, action_space, embed_dim, hidden_dims, device)
    if not args.reset_target and "target_qnet_state_dict" in ckpt:
        target_qnet = _build_model(
            ckpt["target_qnet_state_dict"], n, action_space, embed_dim, hidden_dims, device
        )
    else:
        target_qnet = _build_model(
            ckpt["qnet_state_dict"], n, action_space, embed_dim, hidden_dims, device
        )

    env = SortingNetwork(
        visible_n=n,
        dense_reward=args.dense_reward,
        dense_reward_weight=args.dense_reward_weight,
    )
    env.best_found = ckpt.get("best_found", env.best_found)
    env.best_actions = ckpt.get("best_actions", env.best_actions)

    output_dir = Path(args.output_dir).expanduser().resolve()
    os.makedirs(output_dir, exist_ok=True)

    print(f"\n🚀 Starting resumed training:")
    print(f"  • episodes: {args.episodes}")
    print(f"  • max steps / episode: {args.max_steps_per_episode}")
    print(f"  • batch size: {args.batch_size}")
    print(f"  • lr: {args.lr}")
    print(f"  • buffer: {args.buffer_capacity}")
    print(f"  • epsilon schedule: start={args.restart_epsilon}, "
          f"end={args.end_epsilon}, decay_steps={args.epsilon_decay_steps}")
    print(f"  • checkpoints -> {output_dir}")

    train_dqn(
        n=n,
        env=env,
        qnet=qnet,
        target_qnet=target_qnet,
        num_episodes=args.episodes,
        max_steps_per_episode=args.max_steps_per_episode,
        batch_size=args.batch_size,
        gamma=args.gamma,
        lr=args.lr,
        buffer_capacity=args.buffer_capacity,
        start_epsilon=args.restart_epsilon,
        end_epsilon=args.end_epsilon,
        epsilon_decay_steps=args.epsilon_decay_steps,
        target_update_freq=args.target_update_freq,
        device=device,
        save_freq=args.save_freq,
        checkpoint_path=str(output_dir),
        min_buffer_size=args.min_buffer_size,
    )


if __name__ == "__main__":
    main()

