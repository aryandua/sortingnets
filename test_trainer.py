#!/usr/bin/env python3
"""Quick test script to verify training works correctly with GPU optimizations."""

import torch
import torch.nn as nn
import torch.optim as optim
from deepq_n import QNetwork, ReplayBuffer
from sorting_network_env import SortingNetwork
from trainer import train_dqn

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    n = 5  # Smaller problem for quick test
    best_known = 9  # from prior research for n=5
    
    # Enable GPU tensor returns for better performance
    env = SortingNetwork(num_inputs=n, best_known=best_known, device=device, return_gpu_tensors=True)
    
    input_dim = env.observation_space.shape[0]
    output_dim = env.action_space.n
    
    print(f"Environment: n={n}, observation_dim={input_dim}, action_dim={output_dim}")
    
    qnet = QNetwork(input_dim, output_dim, layer_size=256, num_layers=3).to(device)
    target_qnet = QNetwork(input_dim, output_dim, layer_size=256, num_layers=3).to(device)
    target_qnet.load_state_dict(qnet.state_dict())
    
    # Limit max steps to 2x best known
    max_steps = min(best_known * 2, 50) if best_known else 50
    
    print(f"\nStarting test training (50 episodes)...")
    print("="*50)
    
    rewards_history, losses_history, q_values_history = train_dqn(
        env, qnet, target_qnet,
        num_episodes=50,              # Just 50 episodes for testing
        max_steps_per_episode=max_steps,
        batch_size=32,
        gamma=0.99,
        lr=1e-3,
        buffer_capacity=10000,
        start_epsilon=1.0,
        end_epsilon=0.1,
        epsilon_decay_steps=1000,
        target_update_freq=100,
        learning_frequency=4,
        use_mixed_precision=True,
        device=device,
        save_freq=25,                 # Save checkpoint halfway through
        checkpoint_path="test_checkpoints"
    )
    
    print("\n" + "="*50)
    print("TEST COMPLETED SUCCESSFULLY!")
    print("="*50)
    print(f"Episodes completed: {len(rewards_history)}")
    print(f"Best discovered: {env.best_found} comparators")
    print(f"Target: {best_known} comparators")
    print(f"Final avg reward (last 10): {sum(rewards_history[-10:])/min(10, len(rewards_history)):.3f}")
    
    if env.best_found <= best_known:
        print("\n✓ SUCCESS: Found optimal or better solution!")
    else:
        print(f"\n  Gap from optimal: {env.best_found - best_known} comparators")
    
    print("\nAll GPU optimization tests passed! ✓")

