#!/usr/bin/env python3
"""Benchmark GPU tensor mode vs CPU-numpy mode to measure performance improvement."""

import torch
import time
from deepq_n import QNetwork, ReplayBuffer
from sorting_network_env import SortingNetwork
from trainer import train_dqn

def benchmark_mode(use_gpu_tensors, name, episodes=20):
    """Benchmark training with specified mode."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n = 5
    best_known = 9
    
    env = SortingNetwork(num_inputs=n, best_known=best_known, device=device, return_gpu_tensors=use_gpu_tensors)
    
    input_dim = env.observation_space.shape[0]
    output_dim = env.action_space.n
    
    qnet = QNetwork(input_dim, output_dim, layer_size=256, num_layers=3).to(device)
    target_qnet = QNetwork(input_dim, output_dim, layer_size=256, num_layers=3).to(device)
    target_qnet.load_state_dict(qnet.state_dict())
    
    print(f"\n{'='*60}")
    print(f"Benchmarking: {name}")
    print(f"{'='*60}")
    
    start_time = time.time()
    
    rewards_history, _, _ = train_dqn(
        env, qnet, target_qnet,
        num_episodes=episodes,
        max_steps_per_episode=20,
        batch_size=32,
        gamma=0.99,
        lr=1e-3,
        buffer_capacity=5000,
        start_epsilon=0.5,  # Start lower for faster training
        end_epsilon=0.1,
        epsilon_decay_steps=500,
        target_update_freq=50,
        learning_frequency=4,
        use_mixed_precision=True,
        device=device,
        save_freq=10000,  # Don't save during benchmark
        checkpoint_path="benchmark_checkpoints"
    )
    
    elapsed_time = time.time() - start_time
    
    steps_per_second = (episodes * 20) / elapsed_time  # Approximate
    
    print(f"\n{name} Results:")
    print(f"  Total time: {elapsed_time:.2f}s")
    print(f"  Steps/second: {steps_per_second:.1f}")
    print(f"  Avg reward: {sum(rewards_history)/len(rewards_history):.3f}")
    
    return elapsed_time, steps_per_second

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device != "cuda":
        print("WARNING: CUDA not available. GPU benchmarks will not be meaningful.")
        exit(0)
    
    print("GPU Performance Benchmark")
    print("="*60)
    print("Comparing GPU tensor mode vs CPU-numpy mode")
    print("This will run 2 training sessions of 20 episodes each...")
    
    # Warm up GPU
    print("\nWarming up GPU...")
    benchmark_mode(True, "Warmup", episodes=5)
    
    # Benchmark old mode (CPU-numpy)
    time_old, sps_old = benchmark_mode(False, "OLD MODE (CPU-numpy transfers)", episodes=20)
    
    # Benchmark new mode (GPU tensors)
    time_new, sps_new = benchmark_mode(True, "NEW MODE (GPU tensors)", episodes=20)
    
    # Results
    print(f"\n{'='*60}")
    print("BENCHMARK RESULTS")
    print(f"{'='*60}")
    print(f"Old mode (CPU-numpy):  {time_old:.2f}s  ({sps_old:.1f} steps/sec)")
    print(f"New mode (GPU tensors): {time_new:.2f}s  ({sps_new:.1f} steps/sec)")
    print(f"\nSpeedup: {time_old/time_new:.2f}x faster")
    print(f"Time saved: {time_old - time_new:.2f}s ({100*(time_old-time_new)/time_old:.1f}%)")
    
    if time_new < time_old:
        print("\n✓ GPU optimization WORKING - Training is faster!")
    else:
        print("\n⚠ Warning: GPU mode not faster. Check GPU availability.")

