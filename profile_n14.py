#!/usr/bin/env python3
"""Profile training for n=14 to show timing breakdown and performance."""

import torch
import time
import subprocess
from deepq_n import QNetwork, ReplayBuffer
from sorting_network_env import SortingNetwork
from trainer import train_dqn

def get_gpu_memory():
    """Get current GPU memory usage in MB."""
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=1
        )
        if result.returncode == 0:
            lines = result.stdout.strip().split('\n')
            if lines:
                parts = lines[0].split(',')
                mem_used = int(parts[0].strip())
                mem_total = int(parts[1].strip())
                gpu_util = int(parts[2].strip())
                return mem_used, mem_total, gpu_util
    except:
        pass
    return None, None, None

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    if device != "cuda":
        print("WARNING: CUDA not available. Profiling on CPU.")
    
    n = 14
    best_known = 48  # Best known solution for n=14
    
    print("="*70)
    print(f"PROFILING: Sorting Network n={n}")
    print("="*70)
    
    # Enable GPU tensor returns for better performance
    env = SortingNetwork(num_inputs=n, best_known=best_known, device=device, return_gpu_tensors=True)
    
    input_dim = env.observation_space.shape[0]  # 2^14 * 14 = 229,376 floats
    output_dim = env.action_space.n  # C(14,2) = 91 actions
    
    print(f"Environment setup:")
    print(f"  Inputs (n): {n}")
    print(f"  Observation size: {input_dim:,} floats ({input_dim*4/1024/1024:.2f} MB)")
    print(f"  Action space: {output_dim} possible comparators")
    print(f"  Best known solution: {best_known} comparators")
    print(f"  Device: {device}")
    print()
    
    qnet = QNetwork(input_dim, output_dim, layer_size=1024, num_layers=5).to(device)
    target_qnet = QNetwork(input_dim, output_dim, layer_size=1024, num_layers=5).to(device)
    target_qnet.load_state_dict(qnet.state_dict())
    
    # Count parameters
    total_params = sum(p.numel() for p in qnet.parameters())
    trainable_params = sum(p.numel() for p in qnet.parameters() if p.requires_grad)
    print(f"Q-Network:")
    print(f"  Total parameters: {total_params:,}")
    print(f"  Trainable parameters: {trainable_params:,}")
    print(f"  Model size: ~{total_params * 4 / 1024 / 1024:.1f} MB (fp32)")
    print()
    
    # Check GPU memory before training
    if device == "cuda":
        mem_used_before, mem_total, gpu_util = get_gpu_memory()
        if mem_total:
            print(f"GPU Memory before training:")
            print(f"  Used: {mem_used_before} MB / {mem_total} MB ({100*mem_used_before/mem_total:.1f}%)")
            print(f"  Available: {mem_total - mem_used_before} MB")
            print()
    
    # Run for 200 episodes to get good timing statistics
    num_episodes = 200
    max_steps = best_known * 2  # 96 steps
    
    print(f"Running {num_episodes} episodes for profiling...")
    print(f"Max steps per episode: {max_steps}")
    print("="*70)
    print()
    
    start_time = time.time()
    
    rewards_history, losses_history, q_values_history = train_dqn(
        env, qnet, target_qnet,
        num_episodes=num_episodes,
        max_steps_per_episode=max_steps,
        batch_size=512,
        gamma=0.99,
        lr=3e-4,
        buffer_capacity=200000,
        start_epsilon=1.0,
        end_epsilon=0.03,
        epsilon_decay_steps=400000,
        target_update_freq=2000,
        learning_frequency=4,
        use_mixed_precision=True,
        device=device,
        save_freq=100000,  # Don't save during profiling
        checkpoint_path="profile_checkpoints"
    )
    
    total_time = time.time() - start_time
    
    print("\n" + "="*70)
    print(f"PROFILING RESULTS - {num_episodes} episodes completed")
    print("="*70)
    print(f"Total time: {total_time:.2f}s ({total_time/60:.2f} minutes)")
    print(f"Time per episode: {total_time/num_episodes:.3f}s")
    print(f"Episodes per minute: {num_episodes/(total_time/60):.1f}")
    print(f"Best found: {env.best_found} comparators (target: {best_known})")
    print()
    
    # Check GPU memory after training
    if device == "cuda":
        mem_used_after, mem_total, gpu_util = get_gpu_memory()
        if mem_total:
            print(f"GPU Status after training:")
            print(f"  Memory used: {mem_used_after} MB / {mem_total} MB ({100*mem_used_after/mem_total:.1f}%)")
            print(f"  Memory increase: {mem_used_after - mem_used_before} MB")
            print(f"  GPU utilization: {gpu_util}%")
            print()
    
    # Extrapolate to full training runs
    target_episodes = [5000, 10000, 20000, 30000]
    
    print("="*70)
    print("EXTRAPOLATION TO FULL TRAINING")
    print("="*70)
    for episodes in target_episodes:
        estimated_time = (total_time / num_episodes) * episodes
        hours = estimated_time / 3600
        print(f"{episodes:>6,} episodes: {estimated_time/60:>6.1f} min = {hours:>5.2f} hours")
    print()
    
    # Performance statistics
    total_steps = sum([len(rewards_history)])  # Approximate
    avg_reward = sum(rewards_history) / len(rewards_history) if rewards_history else 0
    
    print("Performance metrics:")
    print(f"  Average reward: {avg_reward:.3f}")
    print(f"  Training throughput: {num_episodes/total_time:.2f} episodes/second")
    if losses_history:
        avg_loss = sum(losses_history[-100:]) / min(len(losses_history), 100)
        print(f"  Average loss (last 100): {avg_loss:.4f}")
    if q_values_history:
        avg_q = sum(q_values_history[-100:]) / min(len(q_values_history), 100)
        print(f"  Average Q-value (last 100): {avg_q:.3f}")
    print()
    
    print("Timing breakdown will be shown above in the last episode output.")
    print("Look for 'Timing Statistics (seconds)' section.")
    print()
    
    # Memory summary
    if device == "cuda":
        torch.cuda.synchronize()
        print("GPU Memory Summary:")
        print(f"  Allocated: {torch.cuda.memory_allocated()/1024**2:.1f} MB")
        print(f"  Reserved: {torch.cuda.memory_reserved()/1024**2:.1f} MB")
        print(f"  Max allocated: {torch.cuda.max_memory_allocated()/1024**2:.1f} MB")

