#!/usr/bin/env python3
"""Profile training for n=12 to show timing breakdown."""

import torch
import time
from deepq_n import QNetwork, ReplayBuffer
from sorting_network_env import SortingNetwork
from trainer import train_dqn

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device != "cuda":
        print("WARNING: CUDA not available. Profiling on CPU.")
    
    n = 12
    best_known = 39  # from prior research for n=12
    
    print("="*70)
    print(f"PROFILING: Sorting Network n={n}")
    print("="*70)
    
    # Enable GPU tensor returns for better performance
    env = SortingNetwork(num_inputs=n, best_known=best_known, device=device, return_gpu_tensors=True)
    
    input_dim = env.observation_space.shape[0]  # 2^12 * 12 = 49,152 floats!
    output_dim = env.action_space.n  # C(12,2) = 66 actions
    
    print(f"Environment setup:")
    print(f"  Inputs (n): {n}")
    print(f"  Observation size: {input_dim:,} floats ({input_dim*4/1024:.1f} KB)")
    print(f"  Action space: {output_dim} possible comparators")
    print(f"  Best known solution: {best_known} comparators")
    print(f"  Device: {device}")
    print()
    
    qnet = QNetwork(input_dim, output_dim, layer_size=1024, num_layers=4).to(device)
    target_qnet = QNetwork(input_dim, output_dim, layer_size=1024, num_layers=4).to(device)
    target_qnet.load_state_dict(qnet.state_dict())
    
    # Count parameters
    total_params = sum(p.numel() for p in qnet.parameters())
    print(f"Q-Network: {total_params:,} parameters")
    print()
    
    # Run for 100 episodes to get good timing statistics
    num_episodes = 100
    max_steps = min(best_known * 2, 100)
    
    print(f"Running {num_episodes} episodes for profiling...")
    print(f"Max steps per episode: {max_steps}")
    print("="*70)
    print()
    
    start_time = time.time()
    
    rewards_history, losses_history, q_values_history = train_dqn(
        env, qnet, target_qnet,
        num_episodes=num_episodes,
        max_steps_per_episode=max_steps,
        batch_size=256,
        gamma=0.99,
        lr=3e-4,
        buffer_capacity=50000,
        start_epsilon=1.0,
        end_epsilon=0.01,
        epsilon_decay_steps=10000,
        target_update_freq=500,
        learning_frequency=4,
        use_mixed_precision=True,
        device=device,
        save_freq=10000,  # Don't save during profiling
        checkpoint_path="profile_checkpoints"
    )
    
    total_time = time.time() - start_time
    
    print("\n" + "="*70)
    print(f"PROFILING RESULTS - {num_episodes} episodes completed")
    print("="*70)
    print(f"Total time: {total_time:.2f}s ({total_time/60:.2f} minutes)")
    print(f"Time per episode: {total_time/num_episodes:.3f}s")
    print(f"Best found: {env.best_found} comparators (target: {best_known})")
    print()
    
    # Extrapolate to 10k episodes
    episodes_10k = 10000
    estimated_time_10k = (total_time / num_episodes) * episodes_10k
    
    print("="*70)
    print(f"EXTRAPOLATION TO {episodes_10k:,} EPISODES")
    print("="*70)
    print(f"Estimated total time: {estimated_time_10k:.1f}s")
    print(f"                    = {estimated_time_10k/60:.1f} minutes")
    print(f"                    = {estimated_time_10k/3600:.2f} hours")
    print()
    
    # The timings are printed by the trainer itself in the last episode
    # Let's also calculate some derived statistics
    
    total_steps = sum([len(rewards_history)])  # Approximate
    avg_reward = sum(rewards_history) / len(rewards_history)
    
    print("Performance metrics:")
    print(f"  Average reward: {avg_reward:.3f}")
    print(f"  Training throughput: {num_episodes/total_time:.2f} episodes/second")
    print()
    
    print("Timing breakdown will be shown above in the last episode output.")
    print("Look for 'Timing Statistics (seconds)' section.")

