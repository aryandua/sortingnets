#!/usr/bin/env python3
"""
Analyze throughput metrics from training logs and generate graphs.
"""

import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import json
import sys
sys.path.insert(0, str(Path(__file__).parent))
from plot_style import setup_plot_style, COLORS

# Apply consistent styling
setup_plot_style()

def parse_log_file(log_path):
    """Parse a log file and extract episode number, steps/s, and episodes/s."""
    data = {
        'episodes': [],
        'steps_per_second': [],
        'episodes_per_second': [],
    }
    
    with open(log_path, 'r') as f:
        lines = f.readlines()
    
    # Parse line by line
    episode_num = None
    time_per_episode = None
    steps_per_sec = None
    
    for i, line in enumerate(lines):
        # Look for episode number
        episode_match = re.search(r'Episode (\d+)/\d+', line)
        if episode_match:
            # If we had data from previous episode, save it
            if episode_num is not None and time_per_episode is not None and steps_per_sec is not None:
                episodes_per_sec = 1.0 / time_per_episode if time_per_episode > 0 else 0
                data['episodes'].append(episode_num)
                data['steps_per_second'].append(steps_per_sec)
                data['episodes_per_second'].append(episodes_per_sec)
            
            # Start tracking new episode
            episode_num = int(episode_match.group(1))
            time_per_episode = None
            steps_per_sec = None
            continue
        
        # Look for time per episode
        time_match = re.search(r'Time per episode:\s+([\d.]+) s', line)
        if time_match and episode_num is not None:
            time_per_episode = float(time_match.group(1))
            continue
        
        # Look for steps per second
        steps_match = re.search(r'Steps per second:\s+([\d.]+)', line)
        if steps_match and episode_num is not None:
            steps_per_sec = float(steps_match.group(1))
            continue
    
    # Don't forget the last episode
    if episode_num is not None and time_per_episode is not None and steps_per_sec is not None:
        episodes_per_sec = 1.0 / time_per_episode if time_per_episode > 0 else 0
        data['episodes'].append(episode_num)
        data['steps_per_second'].append(steps_per_sec)
        data['episodes_per_second'].append(episodes_per_sec)
    
    return data

def filter_warmup(data, warmup_episodes=100):
    """Filter out warmup episodes (first N episodes)."""
    filtered_data = {
        'episodes': [],
        'steps_per_second': [],
        'episodes_per_second': [],
    }
    
    for i, episode in enumerate(data['episodes']):
        if episode >= warmup_episodes:
            filtered_data['episodes'].append(data['episodes'][i])
            filtered_data['steps_per_second'].append(data['steps_per_second'][i])
            filtered_data['episodes_per_second'].append(data['episodes_per_second'][i])
    
    return filtered_data

def compute_statistics(data):
    """Compute mean and std for throughput metrics."""
    return {
        'mean_steps_per_sec': np.mean(data['steps_per_second']),
        'std_steps_per_sec': np.std(data['steps_per_second']),
        'mean_episodes_per_sec': np.mean(data['episodes_per_second']),
        'std_episodes_per_sec': np.std(data['episodes_per_second']),
        'median_steps_per_sec': np.median(data['steps_per_second']),
        'median_episodes_per_sec': np.median(data['episodes_per_second']),
    }

def main():
    logs_dir = Path('/workspace/adua/sortingnets/logs/success_runs')
    output_dir = Path('/workspace/adua/sortingnets/throughput_analysis')
    output_dir.mkdir(exist_ok=True)
    
    # Map of n values to log files
    log_files = {
        7: 'n7_logs_mlpqnet.logs',
        8: 'n8_mlpqnet.log',
        9: 'n9_logs_mlpqnet.logs',
        10: 'n10_logs_mlpqnet.logs',
        11: 'n11_logs_mlpqnet.logs',
        12: 'n12_logs_mlpqnet.logs',
        13: 'n13_logs_mlpqnet_hp4.logs',
        14: 'n14_no_dense_rewards_eps_decay7p5m',
    }
    
    # Parse all log files
    all_data = {}
    all_stats = {}
    
    for n, log_file in sorted(log_files.items()):
        log_path = logs_dir / log_file
        if not log_path.exists():
            print(f"Warning: {log_path} not found, skipping n={n}")
            continue
        
        print(f"Parsing n={n} from {log_file}...")
        data = parse_log_file(log_path)
        
        if len(data['episodes']) == 0:
            print(f"  No data found for n={n}")
            continue
        
        print(f"  Found {len(data['episodes'])} data points")
        
        # Filter warmup episodes
        filtered_data = filter_warmup(data, warmup_episodes=100)
        print(f"  After filtering warmup: {len(filtered_data['episodes'])} data points")
        
        all_data[n] = filtered_data
        all_stats[n] = compute_statistics(filtered_data)
        
        print(f"  Mean steps/s: {all_stats[n]['mean_steps_per_sec']:.1f} ± {all_stats[n]['std_steps_per_sec']:.1f}")
        print(f"  Mean episodes/s: {all_stats[n]['mean_episodes_per_sec']:.2f} ± {all_stats[n]['std_episodes_per_sec']:.2f}")
    
    # Save statistics to JSON
    stats_output = {}
    for n, stats in all_stats.items():
        stats_output[f'n{n}'] = {k: float(v) for k, v in stats.items()}
    
    with open(output_dir / 'throughput_statistics.json', 'w') as f:
        json.dump(stats_output, f, indent=2)
    print(f"\nStatistics saved to {output_dir / 'throughput_statistics.json'}")
    
    # Create graphs
    n_values = sorted(all_data.keys())
    
    # Figure 1: Steps per second
    fig, ax = plt.subplots(figsize=(10, 6))
    
    mean_steps = [all_stats[n]['mean_steps_per_sec'] for n in n_values]
    std_steps = [all_stats[n]['std_steps_per_sec'] for n in n_values]
    
    ax.errorbar(n_values, mean_steps, yerr=std_steps, marker='o', linestyle='-', 
                linewidth=2, markersize=8, capsize=5, capthick=2, color=COLORS[0])
    ax.set_xlabel('Network Size (n)')
    ax.set_ylabel('Steps per Second')
    ax.set_title('Training Throughput: Steps per Second vs Network Size')
    ax.grid(True, alpha=0.3)
    ax.set_xticks(n_values)
    
    # Add values on top of bars
    for n, mean, std in zip(n_values, mean_steps, std_steps):
        ax.text(n, mean + std + max(mean_steps) * 0.02, f'{mean:.0f}', 
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'throughput_steps_per_second.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir / 'throughput_steps_per_second.png'}")
    plt.close()
    
    # Figure 2: Episodes per second
    fig, ax = plt.subplots(figsize=(10, 6))
    
    mean_episodes = [all_stats[n]['mean_episodes_per_sec'] for n in n_values]
    std_episodes = [all_stats[n]['std_episodes_per_sec'] for n in n_values]
    
    ax.errorbar(n_values, mean_episodes, yerr=std_episodes, marker='s', linestyle='-', 
                linewidth=2, markersize=8, capsize=5, capthick=2, color=COLORS[1])
    ax.set_xlabel('Network Size (n)')
    ax.set_ylabel('Episodes per Second')
    ax.set_title('Training Throughput: Episodes per Second vs Network Size')
    ax.grid(True, alpha=0.3)
    ax.set_xticks(n_values)
    
    # Add values on top of bars
    for n, mean, std in zip(n_values, mean_episodes, std_episodes):
        ax.text(n, mean + std + max(mean_episodes) * 0.02, f'{mean:.1f}', 
                ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'throughput_episodes_per_second.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir / 'throughput_episodes_per_second.png'}")
    plt.close()
    
    # Figure 3: Combined plot
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
    
    # Steps per second
    ax1.errorbar(n_values, mean_steps, yerr=std_steps, marker='o', linestyle='-', 
                 linewidth=2, markersize=8, capsize=5, capthick=2, color=COLORS[0])
    ax1.set_xlabel('Network Size (n)')
    ax1.set_ylabel('Steps per Second')
    ax1.set_title('Steps per Second')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(n_values)
    
    # Episodes per second
    ax2.errorbar(n_values, mean_episodes, yerr=std_episodes, marker='s', linestyle='-', 
                 linewidth=2, markersize=8, capsize=5, capthick=2, color=COLORS[1])
    ax2.set_xlabel('Network Size (n)')
    ax2.set_ylabel('Episodes per Second')
    ax2.set_title('Episodes per Second')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(n_values)
    
    fig.suptitle('Training Throughput vs Network Size', y=0.995)
    plt.tight_layout()
    plt.savefig(output_dir / 'throughput_combined.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir / 'throughput_combined.png'}")
    plt.close()
    
    # Figure 4: Time series for each n (showing variation over training)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    axes = axes.flatten()
    
    for idx, n in enumerate(n_values):
        if idx >= len(axes):
            break
        
        data = all_data[n]
        ax = axes[idx]
        
        # Sample data if too many points (plot every 10th point)
        episodes = np.array(data['episodes'])
        steps_ps = np.array(data['steps_per_second'])
        
        if len(episodes) > 500:
            indices = np.arange(0, len(episodes), len(episodes) // 500)
            episodes = episodes[indices]
            steps_ps = steps_ps[indices]
        
        ax.plot(episodes, steps_ps, alpha=0.6, linewidth=1.5, color=COLORS[idx % len(COLORS)])
        ax.axhline(all_stats[n]['mean_steps_per_sec'], color=COLORS[2], linestyle='--', 
                   linewidth=2, label=f"Mean: {all_stats[n]['mean_steps_per_sec']:.0f}")
        ax.set_xlabel('Episode')
        ax.set_ylabel('Steps/s')
        ax.set_title(f'n={n}')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    fig.suptitle('Steps per Second Over Training (Warmup Filtered)')
    plt.tight_layout()
    plt.savefig(output_dir / 'throughput_timeseries.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir / 'throughput_timeseries.png'}")
    plt.close()
    
    print("\n✅ Analysis complete!")
    print(f"All outputs saved to: {output_dir}")

if __name__ == '__main__':
    main()

