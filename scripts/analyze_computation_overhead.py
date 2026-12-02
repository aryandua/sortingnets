#!/usr/bin/env python3
"""
Analyze computational overhead and actual vs expected compute time.
"""

import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import json

def parse_detailed_log_data(log_path):
    """Parse comprehensive data from log file."""
    data = {
        'episode_numbers': [],
        'total_time': [],  # TOTAL time from timing statistics
        'time_per_episode': [],  # Time per episode metric
        'steps_per_episode': [],
        'q_update_time': [],
        'q_update_calls': [],
        'env_step_time': [],
        'env_step_calls': [],
        'action_selection_time': [],
        'replay_sample_time': [],
        'replay_push_time': [],
    }
    
    with open(log_path, 'r') as f:
        lines = f.readlines()
    
    current_episode = None
    in_timing_section = False
    current_data = {}
    
    for i, line in enumerate(lines):
        # Episode number
        episode_match = re.search(r'Episode (\d+)/\d+', line)
        if episode_match:
            if current_episode is not None and current_data:
                # Save previous episode
                data['episode_numbers'].append(current_episode)
                data['total_time'].append(current_data.get('total_time', 0))
                data['time_per_episode'].append(current_data.get('time_per_episode', 0))
                data['steps_per_episode'].append(current_data.get('steps_per_episode', 0))
                data['q_update_time'].append(current_data.get('q_update_time', 0))
                data['q_update_calls'].append(current_data.get('q_update_calls', 0))
                data['env_step_time'].append(current_data.get('env_step_time', 0))
                data['env_step_calls'].append(current_data.get('env_step_calls', 0))
                data['action_selection_time'].append(current_data.get('action_selection_time', 0))
                data['replay_sample_time'].append(current_data.get('replay_sample_time', 0))
                data['replay_push_time'].append(current_data.get('replay_push_time', 0))
            
            current_episode = int(episode_match.group(1))
            current_data = {}
            in_timing_section = False
            continue
        
        # Steps per episode
        steps_match = re.search(r'Avg steps \(last \d+ eps\):\s+(\d+)', line)
        if steps_match and current_episode is not None:
            current_data['steps_per_episode'] = int(steps_match.group(1))
        
        # Time per episode
        time_per_ep_match = re.search(r'Time per episode:\s+([\d.]+) s', line)
        if time_per_ep_match and current_episode is not None:
            current_data['time_per_episode'] = float(time_per_ep_match.group(1))
        
        # Timing section
        if 'Timing Statistics' in line:
            in_timing_section = True
            continue
        
        if in_timing_section and 'Performance Metrics' in line:
            in_timing_section = False
            continue
        
        # Parse timing operations
        if in_timing_section:
            match = re.match(r'(\w+(?:/\w+)?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)', line)
            if match:
                operation = match.group(1)
                total_time = float(match.group(2))
                calls = int(match.group(5))
                
                if operation == 'q_update':
                    current_data['q_update_time'] = total_time
                    current_data['q_update_calls'] = calls
                elif operation == 'env_step':
                    current_data['env_step_time'] = total_time
                    current_data['env_step_calls'] = calls
                elif operation == 'action_selection':
                    current_data['action_selection_time'] = total_time
                elif operation == 'replay_sample':
                    current_data['replay_sample_time'] = total_time
                elif operation == 'replay_push':
                    current_data['replay_push_time'] = total_time
                elif operation == 'TOTAL':
                    current_data['total_time'] = total_time
    
    # Last episode
    if current_episode is not None and current_data:
        data['episode_numbers'].append(current_episode)
        data['total_time'].append(current_data.get('total_time', 0))
        data['time_per_episode'].append(current_data.get('time_per_episode', 0))
        data['steps_per_episode'].append(current_data.get('steps_per_episode', 0))
        data['q_update_time'].append(current_data.get('q_update_time', 0))
        data['q_update_calls'].append(current_data.get('q_update_calls', 0))
        data['env_step_time'].append(current_data.get('env_step_time', 0))
        data['env_step_calls'].append(current_data.get('env_step_calls', 0))
        data['action_selection_time'].append(current_data.get('action_selection_time', 0))
        data['replay_sample_time'].append(current_data.get('replay_sample_time', 0))
        data['replay_push_time'].append(current_data.get('replay_push_time', 0))
    
    return data

def analyze_overhead(data, warmup=100):
    """Analyze computational overhead."""
    # Filter warmup
    indices = [i for i, ep in enumerate(data['episode_numbers']) if ep >= warmup]
    
    filtered = {key: [data[key][i] for i in indices] for key in data.keys()}
    
    # Calculate statistics
    total_time_sum = np.sum(filtered['total_time'])
    total_episodes = len(filtered['episode_numbers'])
    total_q_updates = np.sum(filtered['q_update_calls'])
    total_env_steps = np.sum(filtered['env_step_calls'])
    
    q_update_time_sum = np.sum(filtered['q_update_time'])
    env_step_time_sum = np.sum(filtered['env_step_time'])
    
    # Calculate actual time per episode (using the reported metric)
    actual_time_per_episode = np.mean(filtered['time_per_episode'])
    
    # Calculate accounted vs unaccounted time
    accounted_time = total_time_sum
    actual_total_time = np.sum(filtered['time_per_episode'])
    unaccounted_time = actual_total_time - accounted_time
    
    # Per-call timings
    time_per_q_update = q_update_time_sum / total_q_updates if total_q_updates > 0 else 0
    time_per_env_step = env_step_time_sum / total_env_steps if total_env_steps > 0 else 0
    
    # Q-updates per step
    q_updates_per_step = total_q_updates / total_env_steps if total_env_steps > 0 else 0
    
    stats = {
        'total_episodes': total_episodes,
        'total_q_updates': total_q_updates,
        'total_env_steps': total_env_steps,
        'q_updates_per_step': q_updates_per_step,
        'time_per_q_update_ms': time_per_q_update * 1000,
        'time_per_env_step_ms': time_per_env_step * 1000,
        'actual_time_per_episode_s': actual_time_per_episode,
        'accounted_time_s': accounted_time,
        'actual_total_time_s': actual_total_time,
        'unaccounted_time_s': unaccounted_time,
        'unaccounted_percentage': (unaccounted_time / actual_total_time * 100) if actual_total_time > 0 else 0,
        'q_update_time_s': q_update_time_sum,
        'env_step_time_s': env_step_time_sum,
    }
    
    return stats, filtered

def main():
    logs_dir = Path('/workspace/adua/sortingnets/logs/success_runs')
    output_dir = Path('/workspace/adua/sortingnets/computation_overhead_analysis')
    output_dir.mkdir(exist_ok=True)
    
    log_files = {
        12: 'n12_logs_mlpqnet.logs',
        13: 'n13_logs_mlpqnet_hp4.logs',
        14: 'n14_no_dense_rewards_eps_decay7p5m',
    }
    
    all_stats = {}
    
    for n, log_file in sorted(log_files.items()):
        log_path = logs_dir / log_file
        if not log_path.exists():
            print(f"Warning: {log_path} not found, skipping n={n}")
            continue
        
        print(f"\n{'='*70}")
        print(f"Analyzing n={n}")
        print('='*70)
        
        data = parse_detailed_log_data(log_path)
        stats, filtered = analyze_overhead(data, warmup=100)
        all_stats[n] = stats
        
        print(f"\nTraining Statistics:")
        print(f"  Total episodes analyzed: {stats['total_episodes']:,}")
        print(f"  Total environment steps: {stats['total_env_steps']:,}")
        print(f"  Total Q-updates: {stats['total_q_updates']:,}")
        print(f"  Q-updates per step: {stats['q_updates_per_step']:.2f}")
        
        print(f"\nTiming per Operation:")
        print(f"  Time per Q-update: {stats['time_per_q_update_ms']:.3f} ms")
        print(f"  Time per env step: {stats['time_per_env_step_ms']:.3f} ms")
        print(f"  Time per episode: {stats['actual_time_per_episode_s']:.3f} s")
        
        print(f"\nTime Accounting:")
        print(f"  Actual total time: {stats['actual_total_time_s']:.1f} s ({stats['actual_total_time_s']/3600:.2f} hours)")
        print(f"  Accounted time (in timing stats): {stats['accounted_time_s']:.1f} s ({stats['accounted_time_s']/3600:.2f} hours)")
        print(f"  Unaccounted time: {stats['unaccounted_time_s']:.1f} s ({stats['unaccounted_time_s']/3600:.2f} hours)")
        print(f"  Unaccounted percentage: {stats['unaccounted_percentage']:.1f}%")
        
        # Theoretical computation
        flops_per_pass = 1.2e7
        total_passes = stats['total_q_updates'] * 2  # forward + backward
        total_flops = flops_per_pass * total_passes
        
        # Assume GPU compute (rough estimate for A100/V100)
        # A100: ~312 TFLOPS (FP32), V100: ~15.7 TFLOPS (FP32)
        # But PyTorch overhead reduces this significantly
        gpu_tflops_theoretical = 15  # Conservative estimate for actual PyTorch workload
        theoretical_time_s = total_flops / (gpu_tflops_theoretical * 1e12)
        
        print(f"\nTheoretical Computation Analysis:")
        print(f"  Total passes (fwd+bwd): {total_passes:,}")
        print(f"  Total FLOPs: {total_flops:.2e}")
        print(f"  Theoretical time (@ {gpu_tflops_theoretical} TFLOPS): {theoretical_time_s:.1f} s")
        print(f"  Actual Q-update time: {stats['q_update_time_s']:.1f} s")
        print(f"  Overhead factor: {stats['q_update_time_s']/theoretical_time_s:.1f}x")
        
        # Calculate what the overhead time is going to
        print(f"\nOverhead Breakdown:")
        other_q_learning = (stats['accounted_time_s'] - stats['q_update_time_s'] - 
                           stats['env_step_time_s'])
        print(f"  Q-update (actual): {stats['q_update_time_s']:.1f} s ({stats['q_update_time_s']/stats['actual_total_time_s']*100:.1f}%)")
        print(f"  Other Q-learning ops: {other_q_learning:.1f} s ({other_q_learning/stats['actual_total_time_s']*100:.1f}%)")
        print(f"  Environment: {stats['env_step_time_s']:.1f} s ({stats['env_step_time_s']/stats['actual_total_time_s']*100:.1f}%)")
        print(f"  Unaccounted/overhead: {stats['unaccounted_time_s']:.1f} s ({stats['unaccounted_percentage']:.1f}%)")
    
    # Save statistics
    stats_output = {}
    for n, stats in all_stats.items():
        stats_output[f'n{n}'] = {k: float(v) if isinstance(v, (int, float, np.number)) else v 
                                  for k, v in stats.items()}
    
    with open(output_dir / 'overhead_analysis.json', 'w') as f:
        json.dump(stats_output, f, indent=2)
    print(f"\n\nStatistics saved to {output_dir / 'overhead_analysis.json'}")
    
    # Visualizations
    n_values = sorted(all_stats.keys())
    
    # Figure 1: Overhead comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    
    x = np.arange(len(n_values))
    width = 0.35
    
    accounted = [all_stats[n]['accounted_time_s']/3600 for n in n_values]
    unaccounted = [all_stats[n]['unaccounted_time_s']/3600 for n in n_values]
    
    bars1 = ax.bar(x - width/2, accounted, width, label='Accounted (Timing Stats)', color='#2ca02c')
    bars2 = ax.bar(x + width/2, unaccounted, width, label='Unaccounted Overhead', color='#d62728')
    
    ax.set_xlabel('Network Size (n)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Time (hours)', fontsize=12, fontweight='bold')
    ax.set_title('Accounted vs Unaccounted Time', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels([f'n={n}' for n in n_values])
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add value labels
    for i, (acc, unacc) in enumerate(zip(accounted, unaccounted)):
        ax.text(i - width/2, acc + max(accounted)*0.02, f'{acc:.1f}h', 
                ha='center', va='bottom', fontsize=9)
        ax.text(i + width/2, unacc + max(accounted)*0.02, f'{unacc:.1f}h', 
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'accounted_vs_unaccounted_time.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir / 'accounted_vs_unaccounted_time.png'}")
    plt.close()
    
    # Figure 2: Time per Q-update
    fig, ax = plt.subplots(figsize=(10, 6))
    
    time_per_q = [all_stats[n]['time_per_q_update_ms'] for n in n_values]
    
    ax.bar(x, time_per_q, color='#1f77b4', width=0.6)
    ax.set_xlabel('Network Size (n)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Time per Q-Update (ms)', fontsize=12, fontweight='bold')
    ax.set_title('Average Time per Q-Update Operation', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels([f'n={n}' for n in n_values])
    ax.grid(True, alpha=0.3, axis='y')
    
    for i, val in enumerate(time_per_q):
        ax.text(i, val + max(time_per_q)*0.02, f'{val:.2f} ms', 
                ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'time_per_q_update.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir / 'time_per_q_update.png'}")
    plt.close()
    
    # Figure 3: Q-updates per step
    fig, ax = plt.subplots(figsize=(10, 6))
    
    q_per_step = [all_stats[n]['q_updates_per_step'] for n in n_values]
    
    ax.bar(x, q_per_step, color='#ff7f0e', width=0.6)
    ax.set_xlabel('Network Size (n)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Q-Updates per Environment Step', fontsize=12, fontweight='bold')
    ax.set_title('Training Frequency: Q-Updates per Step', fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels([f'n={n}' for n in n_values])
    ax.grid(True, alpha=0.3, axis='y')
    
    for i, val in enumerate(q_per_step):
        ax.text(i, val + max(q_per_step)*0.02, f'{val:.2f}', 
                ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'q_updates_per_step.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir / 'q_updates_per_step.png'}")
    plt.close()
    
    print("\n✅ Overhead analysis complete!")
    print(f"All outputs saved to: {output_dir}")

if __name__ == '__main__':
    main()

