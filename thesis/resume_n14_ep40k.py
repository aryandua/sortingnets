#!/usr/bin/env python3
"""
Resume training from checkpoint at episode 40000 with updated plateau patience (6000 episodes).
"""

import math
import os
import torch

from deepq_n import MLPQNetwork
from sorting_network_env import SortingNetwork
from trainer import train_dqn

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint_path = "checkpoints/checkpoint_ep40000.pt"
    
    print(f"🔁 Loading checkpoint from {checkpoint_path}...")
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    # Print checkpoint info
    print(f"  • Episode: {ckpt.get('episode')}")
    print(f"  • Best found: {ckpt.get('best_found')} comparators")
    print(f"  • Current epsilon: {ckpt.get('epsilon', 0):.4f}")
    print(f"  • Global step: {ckpt.get('global_step')}")
    
    n = 14
    action_space = math.comb(n, 2)
    
    # Reconstruct the model architecture
    qnet = MLPQNetwork(n=n, action_space=action_space, embed_dim=512).to(device)
    target_qnet = MLPQNetwork(n=n, action_space=action_space, embed_dim=512).to(device)
    
    # Load the saved weights
    qnet.load_state_dict(ckpt["qnet_state_dict"])
    target_qnet.load_state_dict(ckpt["target_qnet_state_dict"])
    
    # Restore environment state
    env = SortingNetwork(visible_n=n, dense_reward=False, move_on_factor=1.0)
    env.best_found = ckpt.get("best_found", env.best_found)
    env.best_actions = ckpt.get("best_actions", env.best_actions)
    
    print(f"\n🚀 Resuming training with updated plateau patience (6000 episodes)")
    print(f"  • Starting from episode: {ckpt.get('episode')}")
    print(f"  • Target episodes: 150,000")
    print(f"  • Remaining episodes: {150_000 - ckpt.get('episode', 0)}")
    print(f"  • Plateau patience: 6000 episodes (was 2000)")
    print(f"  • Current best: {env.best_found} comparators")
    
    # Resume training with same hyperparameters as original run
    # BUT: Increase min_buffer_size and use higher epsilon to fill replay buffer
    # with diverse experiences before training starts
    rewards_history, losses_history, q_values_history = train_dqn(
        n,
        env,
        qnet,
        target_qnet,
        num_episodes=150_000 - ckpt.get('episode', 0),  # Continue to 150k total
        max_steps_per_episode=512,
        batch_size=32,
        gamma=0.99,
        lr=1e-5,  # Lower LR for stability (was 3e-5)
        buffer_capacity=100_000,
        start_epsilon=0.5,  # Higher epsilon to fill buffer with diverse data
        end_epsilon=0.01,
        epsilon_decay_steps=7_500_000,
        target_update_freq=100,
        device=device,
        save_freq=1000,
        checkpoint_path="checkpoints",
        min_buffer_size=50_000,  # Fill buffer more before training (was 10k)
    )
    
    print("\n" + "=" * 50)
    print("Training completed!")
    print("=" * 50)
    print(f"Best discovered comparator count: {env.best_found}")
    
    final_checkpoint = {
        "qnet_state_dict": qnet.state_dict(),
        "target_qnet_state_dict": target_qnet.state_dict(),
        "best_found": env.best_found,
        "best_actions": env.best_actions,
        "rewards_history": rewards_history,
        "n": n,
    }
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(final_checkpoint, "checkpoints/final_model_resumed.pt")
    print("\nFinal model saved to checkpoints/final_model_resumed.pt")

if __name__ == "__main__":
    main()

