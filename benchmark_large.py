#!/usr/bin/env python3
"""Benchmark with larger problem size (n=10) where transfers matter more."""

import torch
import time
from deepq_n import QNetwork, ReplayBuffer
from sorting_network_env import SortingNetwork
from trainer import train_dqn

def benchmark_mode(use_gpu_tensors, name, episodes=10):
    """Benchmark training with specified mode."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n = 10  # Larger problem!
    best_known = 29
    
    env = SortingNetwork(num_inputs=n, best_known=best_known, device=device, return_gpu_tensors=use_gpu_tensors)
    
    input_dim = env.observation_space.shape[0]  # 10,240 for n=10!
    output_dim = env.action_space.n
    
    print(f"Observation size: {input_dim} floats ({input_dim*4} bytes)")
    
    qnet = QNetwork(input_dim, output_dim, layer_size=512, num_layers=3).to(device)
    target_qnet = QNetwork(input_dim, output_dim, layer_size=512, num_layers=3).to(device)
    target_qnet.load_state_dict(qnet.state_dict())
    
    print(f"\n{'='*60}")
    print(f"Benchmarking: {name}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    rewards_history, _, _ = train_dqn(
        env, qnet, target_qnet,
        num_episodes=episodes,
        max_steps_per_episode=30,
        batch_size=64,
        gamma=0.99,
        lr=1e-3,
        buffer_capacity=10000,
        start_epsilon=0.5,
        end_epsilon=0.1,
        epsilon_decay_steps=200,
        target_update_freq=50,
        learning_frequency=4,
        use_mixed_precision=True,
        device=device,
        save_freq=10000,
        checkpoint_path="benchmark_large_checkpoints"
    )
    
    elapsed_time = time.time() - start_time
    steps_per_second = (episodes * 30) / elapsed_time
    
    print(f"\n{name} Results:")
    print(f"  Total time: {elapsed_time:.2f}s")
    print(f"  Steps/second: {steps_per_second:.1f}")
    
    return elapsed_time, steps_per_second

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device != "cuda":
        print("WARNING: CUDA not available. Skipping benchmark.")
        exit(0)
    
    print("GPU Performance Benchmark - LARGE PROBLEM (n=10)")
    print("="*60)
    print("Observation size: 10,240 floats (40KB per transfer)")
    print("This makes GPU↔CPU transfer overhead significant")
    print("\nRunning 2 sessions of 10 episodes each...")
    
    # Warm up
    print("\nWarming up...")
    benchmark_mode(True, "Warmup", episodes=2)
    
    # Benchmark old mode
    time_old, sps_old = benchmark_mode(False, "OLD MODE (CPU-numpy transfers)", episodes=10)
    
    # Benchmark new mode
    time_new, sps_new = benchmark_mode(True, "NEW MODE (GPU tensors)", episodes=10)
    
    # Results
    print(f"\n{'='*60}")
    print("BENCHMARK RESULTS (n=10, observation=10,240 floats)")
    print(f"{'='*60}")
    print(f"Old mode (CPU-numpy):  {time_old:.2f}s  ({sps_old:.1f} steps/sec)")
    print(f"New mode (GPU tensors): {time_new:.2f}s  ({sps_new:.1f} steps/sec)")
    print(f"\nSpeedup: {time_old/time_new:.2f}x faster")
    print(f"Time saved: {time_old - time_new:.2f}s ({100*(time_old-time_new)/time_old:.1f}%)")
    
    if time_new < time_old * 0.95:
        print("\n✓ GPU optimization provides SIGNIFICANT speedup!")
        print(f"  For 20,000 episodes, this saves ~{(time_old-time_new)*2000:.0f}s ({(time_old-time_new)*2000/3600:.1f} hours)")
    elif time_new < time_old:
        print("\n✓ GPU optimization provides modest speedup")
    else:
        print("\n⚠ No speedup detected - transfers may not be the bottleneck")

