#!/usr/bin/env python3
"""Benchmark only the first 3 transitions from initial state."""

import time
import numpy as np
import matplotlib.pyplot as plt
import torch
from sorting_network_env import SortingNetwork

def benchmark_first_3_steps(n: int, num_trials: int = 100, warmup: int = 20) -> tuple:
    """
    Benchmark the average time for the first 3 transitions from reset.
    
    Args:
        n: Number of elements to sort
        num_trials: Number of times to repeat the 3-step sequence
        warmup: Number of warmup trials
        
    Returns:
        Mean and std of time per transition (ms) for first 3 steps
    """
    # Create environment without dense rewards
    move_on_dict = {n: 10000.0 for n in range(4, 17)}
    env = SortingNetwork(
        visible_n=n,
        dense_reward=False,
        terminal_reward=2.0,
        step_penalty=1.0,
        move_on_factor=move_on_dict
    )
    
    print(f"  Warming up for n={n}...")
    # Warmup phase
    for _ in range(warmup):
        env.reset()
        for step in range(3):
            action = env.action_space.sample()
            env.step(action)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
    
    print(f"  Benchmarking first 3 steps for n={n}...")
    all_times = []
    
    for trial in range(num_trials):
        env.reset()
        
        # Measure first 3 steps
        for step in range(3):
            action = env.action_space.sample()
            
            # Synchronize before timing
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            start_time = time.perf_counter()
            env.step(action)
            
            # Synchronize after to ensure operation is complete
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            end_time = time.perf_counter()
            all_times.append(end_time - start_time)
    
    # Convert to milliseconds
    times_ms = np.array(all_times) * 1000
    mean_time = np.mean(times_ms)
    std_time = np.std(times_ms)
    
    # Also report by step position
    step_times = [times_ms[i::3] for i in range(3)]
    step_means = [np.mean(st) for st in step_times]
    
    print(f"  n={n}: Overall={mean_time:.4f}±{std_time:.4f} ms")
    print(f"    Step 1: {step_means[0]:.4f} ms, Step 2: {step_means[1]:.4f} ms, Step 3: {step_means[2]:.4f} ms")
    
    return mean_time, std_time, step_means

def main():
    print("Benchmarking FIRST 3 STEPS ONLY for each n...")
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print()
    
    n_values = list(range(4, 15))  # n=4 to n=14
    mean_times = []
    std_times = []
    state_sizes = []
    step1_times = []
    step2_times = []
    step3_times = []
    
    for n in n_values:
        print(f"\nBenchmarking n={n} (state space size: {1 << n})")
        mean_time, std_time, step_means = benchmark_first_3_steps(n, num_trials=100, warmup=20)
        mean_times.append(mean_time)
        std_times.append(std_time)
        state_sizes.append(1 << n)
        step1_times.append(step_means[0])
        step2_times.append(step_means[1])
        step3_times.append(step_means[2])
    
    # Create the plot
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Time vs n (linear scale)
    ax1 = axes[0, 0]
    ax1.errorbar(n_values, mean_times, yerr=std_times, marker='o', capsize=5, 
                 linewidth=2, markersize=8, label='Mean ± Std', color='blue')
    ax1.plot(n_values, step1_times, 'ro-', linewidth=2, markersize=6, label='Step 1', alpha=0.7)
    ax1.plot(n_values, step2_times, 'go-', linewidth=2, markersize=6, label='Step 2', alpha=0.7)
    ax1.plot(n_values, step3_times, 'mo-', linewidth=2, markersize=6, label='Step 3', alpha=0.7)
    ax1.set_xlabel('n (number of elements)', fontsize=12, fontweight='bold')
    ax1.set_ylabel('Time per transition (ms)', fontsize=12, fontweight='bold')
    ax1.set_title('First 3 Steps: Transition Time vs n', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=10)
    
    # Plot 2: Time vs state space size (log-log scale)
    ax2 = axes[0, 1]
    ax2.errorbar(state_sizes, mean_times, yerr=std_times, marker='o', capsize=5,
                 linewidth=2, markersize=8, label='Mean ± Std', color='blue')
    ax2.set_xlabel('State space size (2^n)', fontsize=12, fontweight='bold')
    ax2.set_ylabel('Time per transition (ms)', fontsize=12, fontweight='bold')
    ax2.set_title('First 3 Steps: Time vs State Space (log-log)', fontsize=14, fontweight='bold')
    ax2.set_xscale('log')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3, which='both')
    ax2.legend(fontsize=10)
    
    # Plot 3: Step-by-step breakdown
    ax3 = axes[1, 0]
    width = 0.25
    x = np.arange(len(n_values))
    ax3.bar(x - width, step1_times, width, label='Step 1', alpha=0.8, color='red')
    ax3.bar(x, step2_times, width, label='Step 2', alpha=0.8, color='green')
    ax3.bar(x + width, step3_times, width, label='Step 3', alpha=0.8, color='magenta')
    ax3.set_xlabel('n (number of elements)', fontsize=12, fontweight='bold')
    ax3.set_ylabel('Time per transition (ms)', fontsize=12, fontweight='bold')
    ax3.set_title('Time by Step Position', fontsize=14, fontweight='bold')
    ax3.set_xticks(x)
    ax3.set_xticklabels(n_values)
    ax3.legend(fontsize=10)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # Plot 4: Comparison with theoretical O(2^n)
    ax4 = axes[1, 1]
    # Normalize to n=4
    norm_times = [t / mean_times[0] for t in mean_times]
    norm_state_space = [s / state_sizes[0] for s in state_sizes]
    # Theoretical linear scaling with state space
    theoretical = norm_state_space
    
    ax4.semilogy(n_values, norm_state_space, 'r--', linewidth=3, label='O(2^n) - State Space', alpha=0.7)
    ax4.semilogy(n_values, norm_times, 'bo-', linewidth=3, markersize=8, label='Actual Time')
    ax4.axhline(y=1, color='black', linestyle='--', alpha=0.3)
    ax4.set_xlabel('n (number of elements)', fontsize=12, fontweight='bold')
    ax4.set_ylabel('Normalized Growth (relative to n=4)', fontsize=12, fontweight='bold')
    ax4.set_title('Actual Time vs Theoretical O(2^n)\n(measuring full state space)', 
                  fontsize=14, fontweight='bold')
    ax4.legend(fontsize=11)
    ax4.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    
    # Save the figure
    output_path = '/workspace/adua/sortingnets/outputs/first_3_steps_benchmark.png'
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Graph saved to {output_path}")
    
    # Also save the raw data
    data_path = '/workspace/adua/sortingnets/outputs/first_3_steps_benchmark.txt'
    with open(data_path, 'w') as f:
        f.write("n\tstate_size\tmean_time_ms\tstd_time_ms\tstep1_ms\tstep2_ms\tstep3_ms\n")
        for i, n in enumerate(n_values):
            f.write(f"{n}\t{state_sizes[i]}\t{mean_times[i]:.6f}\t{std_times[i]:.6f}\t"
                   f"{step1_times[i]:.6f}\t{step2_times[i]:.6f}\t{step3_times[i]:.6f}\n")
    print(f"✅ Data saved to {data_path}")
    
    # Print summary statistics
    print("\n" + "="*80)
    print("SUMMARY: FIRST 3 STEPS BENCHMARK")
    print("="*80)
    print(f"Device: {'CUDA' if torch.cuda.is_available() else 'CPU'}")
    print(f"\n{'n':<4} {'State Size':<10} {'Mean (ms)':<12} {'Std (ms)':<10} {'Step 1':<10} {'Step 2':<10} {'Step 3':<10}")
    print("-"*80)
    for i, n in enumerate(n_values):
        print(f"{n:<4} {state_sizes[i]:<10} {mean_times[i]:<12.4f} {std_times[i]:<10.4f} "
              f"{step1_times[i]:<10.4f} {step2_times[i]:<10.4f} {step3_times[i]:<10.4f}")
    
    # Calculate growth rates
    if len(mean_times) > 1:
        growth_rates = []
        for i in range(1, len(mean_times)):
            rate = mean_times[i] / mean_times[i-1]
            growth_rates.append(rate)
        avg_growth = np.mean(growth_rates)
        print(f"\nAverage growth rate per increment of n: {avg_growth:.3f}x")
        print(f"State space grows by: 2.00x per increment of n")
        print(f"Time complexity appears to be: O(2^{np.log2(avg_growth):.2f}*n)")
    
    # Compare n=4 vs n=14
    print(f"\nScaling from n=4 to n=14:")
    print(f"  State space increased: {state_sizes[-1] / state_sizes[0]:.1f}x")
    print(f"  Time increased: {mean_times[-1] / mean_times[0]:.2f}x")
    
    plt.show()

if __name__ == "__main__":
    main()




