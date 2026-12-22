#!/usr/bin/env python3
"""Benchmark state transition times for different values of n."""

import time
import numpy as np
import matplotlib.pyplot as plt
import torch
from sorting_network_env import SortingNetwork

def benchmark_transitions(n: int, num_iterations: int = 1000, warmup: int = 100) -> float:
    """
    Benchmark the average time for a single state transition.
    
    Args:
        n: Number of elements to sort
        num_iterations: Number of transitions to measure
        warmup: Number of warmup iterations before measurement
        
    Returns:
        Average time per transition in milliseconds
    """
    # Create environment without dense rewards
    # Use very high move_on_factor to prevent victory condition
    move_on_dict = {n: 10000.0 for n in range(4, 17)}
    env = SortingNetwork(
        visible_n=n,
        dense_reward=False,
        terminal_reward=2.0,
        step_penalty=1.0,
        move_on_factor=move_on_dict
    )
    # Override the step method's victory celebration to prevent environment changes
    original_visible_n = env.visible_n
    env.reset()
    
    # Warmup phase to ensure GPU is ready
    print(f"  Warming up for n={n}...")
    for _ in range(warmup):
        action = env.action_space.sample()
        env.step(action)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
    
    # Reset for actual benchmark
    env.reset()
    
    # Benchmark phase
    print(f"  Benchmarking for n={n}...")
    times = []
    
    for i in range(num_iterations):
        action = env.action_space.sample()
        
        # Synchronize before timing if using GPU
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        start_time = time.perf_counter()
        env.step(action)
        
        # Synchronize after to ensure operation is complete
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        
        end_time = time.perf_counter()
        times.append(end_time - start_time)
        
        # Ensure visible_n hasn't changed (prevent auto-progression)
        if env.visible_n != original_visible_n:
            break
        
        # Reset if done to continue benchmarking
        if len(env.state) == 1:  # All states sorted
            env.reset()
    
    # Convert to milliseconds and return mean
    times_ms = np.array(times) * 1000
    mean_time = np.mean(times_ms)
    std_time = np.std(times_ms)
    
    print(f"  n={n}: {mean_time:.4f} ± {std_time:.4f} ms per transition")
    
    return mean_time, std_time

def main():
    print("Starting benchmark of state transitions...")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print()
    
    n_values = list(range(4, 15))  # n=4 to n=14
    mean_times = []
    std_times = []
    state_sizes = []
    
    for n in n_values:
        print(f"\nBenchmarking n={n} (state space size: {1 << n})")
        # Use fewer iterations for larger n to speed up
        num_iters = max(200, 1000 - (n - 4) * 80)
        mean_time, std_time = benchmark_transitions(n, num_iterations=num_iters, warmup=50)
        mean_times.append(mean_time)
        std_times.append(std_time)
        state_sizes.append(1 << n)
    
    # Create the plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    
    # Plot 1: Time vs n (linear scale)
    ax1.errorbar(n_values, mean_times, yerr=std_times, marker='o', capsize=5, 
                 linewidth=2, markersize=8, label='Mean ± Std')
    ax1.set_xlabel('n (number of elements)', fontsize=12)
    ax1.set_ylabel('Time per transition (ms)', fontsize=12)
    ax1.set_title('State Transition Time vs n\n(without dense rewards)', fontsize=14)
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # Add state space size as secondary x-axis
    ax1_top = ax1.twiny()
    ax1_top.set_xlim(ax1.get_xlim())
    ax1_top.set_xticks(n_values[::2])  # Every other value to avoid crowding
    ax1_top.set_xticklabels([f'{1<<n}' for n in n_values[::2]], fontsize=9)
    ax1_top.set_xlabel('State space size (2^n)', fontsize=10)
    
    # Plot 2: Time vs state space size (log-log scale)
    ax2.errorbar(state_sizes, mean_times, yerr=std_times, marker='o', capsize=5,
                 linewidth=2, markersize=8, label='Mean ± Std')
    ax2.set_xlabel('State space size (2^n)', fontsize=12)
    ax2.set_ylabel('Time per transition (ms)', fontsize=12)
    ax2.set_title('State Transition Time vs State Space Size\n(log-log scale)', fontsize=14)
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3, which='both')
    ax2.legend()
    
    plt.tight_layout()
    
    # Save the figure
    output_path = '/workspace/adua/sortingnets/outputs/transition_benchmark.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Graph saved to {output_path}")
    
    # Also save the raw data
    data_path = '/workspace/adua/sortingnets/outputs/transition_benchmark.txt'
    with open(data_path, 'w') as f:
        f.write("n\tstate_size\tmean_time_ms\tstd_time_ms\n")
        for n, size, mean, std in zip(n_values, state_sizes, mean_times, std_times):
            f.write(f"{n}\t{size}\t{mean:.6f}\t{std:.6f}\n")
    print(f"✅ Data saved to {data_path}")
    
    # Print summary statistics
    print("\n" + "="*60)
    print("SUMMARY")
    print("="*60)
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"\n{'n':<6} {'State Size':<12} {'Mean (ms)':<15} {'Std (ms)':<10}")
    print("-"*60)
    for n, size, mean, std in zip(n_values, state_sizes, mean_times, std_times):
        print(f"{n:<6} {size:<12} {mean:<15.4f} {std:<10.4f}")
    
    # Calculate growth rate
    if len(mean_times) > 1:
        growth_rates = []
        for i in range(1, len(mean_times)):
            rate = mean_times[i] / mean_times[i-1]
            growth_rates.append(rate)
        avg_growth = np.mean(growth_rates)
        print(f"\nAverage growth rate per increment of n: {avg_growth:.2f}x")
    
    plt.show()

if __name__ == "__main__":
    main()

