#!/usr/bin/env python3
"""
Analyze time spent on Q-learning operations vs environment operations.
"""

import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import json

def parse_timing_statistics(log_path):
    """Parse timing statistics from log file."""
    data = {
        'episodes': [],
        'action_selection': [],
        'env_reset': [],
        'env_step': [],
        'obs_conversion': [],
        'replay_push': [],
        'replay_sample': [],
        'q_update': [],
        'target_update': [],
        'training_step': [],  # Some logs may have this
        'other_overhead': [],
        'total': [],
    }
    
    with open(log_path, 'r') as f:
        lines = f.readlines()
    
    current_episode = None
    in_timing_section = False
    timing_data = {}
    
    for i, line in enumerate(lines):
        # Look for episode number
        episode_match = re.search(r'Episode (\d+)/\d+', line)
        if episode_match:
            # Save previous episode data if we have it
            if current_episode is not None and timing_data:
                data['episodes'].append(current_episode)
                for key in ['action_selection', 'env_reset', 'env_step', 'obs_conversion', 
                           'replay_push', 'replay_sample', 'q_update', 'target_update', 
                           'training_step', 'other_overhead', 'total']:
                    data[key].append(timing_data.get(key, 0.0))
                timing_data = {}
            
            current_episode = int(episode_match.group(1))
            in_timing_section = False
            continue
        
        # Check if we're entering timing statistics section
        if 'Timing Statistics' in line:
            in_timing_section = True
            continue
        
        # Check if we've left timing section
        if in_timing_section and 'Performance Metrics' in line:
            in_timing_section = False
            continue
        
        # Parse timing data
        if in_timing_section:
            # Parse operation lines (format: "operation   total  per_call  %  calls")
            match = re.match(r'(\w+(?:/\w+)?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)', line)
            if match:
                operation = match.group(1)
                total_time = float(match.group(2))
                percentage = float(match.group(4))
                
                # Map operation names
                op_map = {
                    'action_selection': 'action_selection',
                    'env_reset': 'env_reset',
                    'env_step': 'env_step',
                    'obs_conversion': 'obs_conversion',
                    'replay_push': 'replay_push',
                    'replay_sample': 'replay_sample',
                    'q_update': 'q_update',
                    'target_update': 'target_update',
                    'training_step': 'training_step',
                    'other/overhead': 'other_overhead',
                    'TOTAL': 'total',
                }
                
                if operation in op_map:
                    timing_data[op_map[operation]] = percentage
    
    # Don't forget last episode
    if current_episode is not None and timing_data:
        data['episodes'].append(current_episode)
        for key in ['action_selection', 'env_reset', 'env_step', 'obs_conversion', 
                   'replay_push', 'replay_sample', 'q_update', 'target_update', 
                   'training_step', 'other_overhead', 'total']:
            data[key].append(timing_data.get(key, 0.0))
    
    return data

def categorize_operations(data):
    """Categorize operations into Q-learning vs environment."""
    categorized = {
        'episodes': data['episodes'],
        'q_learning': [],  # action_selection, q_update, replay_push, replay_sample, target_update, training_step
        'environment': [],  # env_reset, env_step
        'other': [],  # obs_conversion, other_overhead
    }
    
    for i in range(len(data['episodes'])):
        q_learning_time = (
            data['action_selection'][i] + 
            data['q_update'][i] +
            data['replay_push'][i] + 
            data['replay_sample'][i] +
            data['target_update'][i] +
            data['training_step'][i]
        )
        
        environment_time = (
            data['env_reset'][i] + 
            data['env_step'][i]
        )
        
        other_time = (
            data['obs_conversion'][i] + 
            data['other_overhead'][i]
        )
        
        categorized['q_learning'].append(q_learning_time)
        categorized['environment'].append(environment_time)
        categorized['other'].append(other_time)
    
    return categorized

def filter_warmup(data, warmup_episodes=100):
    """Filter out warmup episodes."""
    filtered = {key: [] for key in data.keys()}
    
    for i, episode in enumerate(data['episodes']):
        if episode >= warmup_episodes:
            for key in data.keys():
                filtered[key].append(data[key][i])
    
    return filtered

def compute_statistics(data):
    """Compute mean and std for each category."""
    return {
        'mean_q_learning': np.mean(data['q_learning']),
        'std_q_learning': np.std(data['q_learning']),
        'mean_environment': np.mean(data['environment']),
        'std_environment': np.std(data['environment']),
        'mean_other': np.mean(data['other']),
        'std_other': np.std(data['other']),
    }

def main():
    logs_dir = Path('/workspace/adua/sortingnets/logs/success_runs')
    output_dir = Path('/workspace/adua/sortingnets/qlearning_time_analysis')
    output_dir.mkdir(exist_ok=True)
    
    # Focus on n=12, 13, 14
    log_files = {
        12: 'n12_logs_mlpqnet.logs',
        13: 'n13_logs_mlpqnet_hp4.logs',
        14: 'n14_no_dense_rewards_eps_decay7p5m',
    }
    
    all_data = {}
    all_stats = {}
    
    for n, log_file in sorted(log_files.items()):
        log_path = logs_dir / log_file
        if not log_path.exists():
            print(f"Warning: {log_path} not found, skipping n={n}")
            continue
        
        print(f"Parsing n={n} from {log_file}...")
        timing_data = parse_timing_statistics(log_path)
        
        if len(timing_data['episodes']) == 0:
            print(f"  No data found for n={n}")
            continue
        
        print(f"  Found {len(timing_data['episodes'])} data points")
        
        # Categorize operations
        categorized = categorize_operations(timing_data)
        
        # Filter warmup
        filtered = filter_warmup(categorized, warmup_episodes=100)
        print(f"  After filtering warmup: {len(filtered['episodes'])} data points")
        
        all_data[n] = filtered
        all_stats[n] = compute_statistics(filtered)
        
        print(f"  Q-learning time: {all_stats[n]['mean_q_learning']:.1f}% ± {all_stats[n]['std_q_learning']:.1f}%")
        print(f"  Environment time: {all_stats[n]['mean_environment']:.1f}% ± {all_stats[n]['std_environment']:.1f}%")
        print(f"  Other time: {all_stats[n]['mean_other']:.1f}% ± {all_stats[n]['std_other']:.1f}%")
    
    # Save statistics
    stats_output = {}
    for n, stats in all_stats.items():
        stats_output[f'n{n}'] = {k: float(v) for k, v in stats.items()}
    
    with open(output_dir / 'qlearning_time_statistics.json', 'w') as f:
        json.dump(stats_output, f, indent=2)
    print(f"\nStatistics saved to {output_dir / 'qlearning_time_statistics.json'}")
    
    # Create visualizations
    n_values = sorted(all_data.keys())
    
    # Figure 1: Stacked bar chart showing percentage breakdown
    fig, ax = plt.subplots(figsize=(10, 6))
    
    mean_q_learning = [all_stats[n]['mean_q_learning'] for n in n_values]
    mean_environment = [all_stats[n]['mean_environment'] for n in n_values]
    mean_other = [all_stats[n]['mean_other'] for n in n_values]
    
    x = np.arange(len(n_values))
    width = 0.6
    
    bars1 = ax.bar(x, mean_q_learning, width, label='Q-Learning', color='#1f77b4')
    bars2 = ax.bar(x, mean_environment, width, bottom=mean_q_learning, 
                   label='Environment', color='#ff7f0e')
    bars3 = ax.bar(x, mean_other, width, 
                   bottom=[q+e for q, e in zip(mean_q_learning, mean_environment)],
                   label='Other', color='#2ca02c')
    
    ax.set_xlabel('Network Size (n)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage of Time (%)', fontsize=12, fontweight='bold')
    ax.set_title('Time Distribution: Q-Learning vs Environment Operations', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels([f'n={n}' for n in n_values])
    ax.legend(fontsize=11)
    ax.set_ylim(0, 100)
    ax.grid(True, alpha=0.3, axis='y')
    
    # Add percentage labels on bars
    for i, (q, e, o) in enumerate(zip(mean_q_learning, mean_environment, mean_other)):
        if q > 5:
            ax.text(i, q/2, f'{q:.1f}%', ha='center', va='center', 
                   fontweight='bold', fontsize=10, color='white')
        if e > 5:
            ax.text(i, q + e/2, f'{e:.1f}%', ha='center', va='center', 
                   fontweight='bold', fontsize=10, color='white')
        if o > 5:
            ax.text(i, q + e + o/2, f'{o:.1f}%', ha='center', va='center', 
                   fontweight='bold', fontsize=10, color='white')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'time_distribution_stacked.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir / 'time_distribution_stacked.png'}")
    plt.close()
    
    # Figure 2: Side-by-side comparison with error bars
    fig, ax = plt.subplots(figsize=(12, 6))
    
    x = np.arange(len(n_values))
    width = 0.25
    
    std_q_learning = [all_stats[n]['std_q_learning'] for n in n_values]
    std_environment = [all_stats[n]['std_environment'] for n in n_values]
    std_other = [all_stats[n]['std_other'] for n in n_values]
    
    bars1 = ax.bar(x - width, mean_q_learning, width, yerr=std_q_learning,
                   label='Q-Learning', color='#1f77b4', capsize=5)
    bars2 = ax.bar(x, mean_environment, width, yerr=std_environment,
                   label='Environment', color='#ff7f0e', capsize=5)
    bars3 = ax.bar(x + width, mean_other, width, yerr=std_other,
                   label='Other', color='#2ca02c', capsize=5)
    
    ax.set_xlabel('Network Size (n)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage of Time (%)', fontsize=12, fontweight='bold')
    ax.set_title('Time Distribution Comparison', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels([f'n={n}' for n in n_values])
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'time_distribution_grouped.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir / 'time_distribution_grouped.png'}")
    plt.close()
    
    # Figure 3: Time series showing evolution over training
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    for idx, n in enumerate(n_values):
        data = all_data[n]
        ax = axes[idx]
        
        episodes = np.array(data['episodes'])
        q_learning = np.array(data['q_learning'])
        environment = np.array(data['environment'])
        other = np.array(data['other'])
        
        # Sample if too many points
        if len(episodes) > 500:
            indices = np.arange(0, len(episodes), len(episodes) // 500)
            episodes = episodes[indices]
            q_learning = q_learning[indices]
            environment = environment[indices]
            other = other[indices]
        
        ax.plot(episodes, q_learning, label='Q-Learning', alpha=0.7, linewidth=1)
        ax.plot(episodes, environment, label='Environment', alpha=0.7, linewidth=1)
        ax.plot(episodes, other, label='Other', alpha=0.7, linewidth=1)
        
        # Add mean lines
        ax.axhline(all_stats[n]['mean_q_learning'], color='#1f77b4', 
                  linestyle='--', linewidth=2, alpha=0.5)
        ax.axhline(all_stats[n]['mean_environment'], color='#ff7f0e', 
                  linestyle='--', linewidth=2, alpha=0.5)
        
        ax.set_xlabel('Episode', fontsize=11)
        ax.set_ylabel('Time (%)', fontsize=11)
        ax.set_title(f'n={n}', fontsize=12, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        ax.set_ylim(0, 100)
    
    fig.suptitle('Time Distribution Evolution Over Training', 
                 fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_dir / 'time_distribution_timeseries.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir / 'time_distribution_timeseries.png'}")
    plt.close()
    
    # Figure 4: Detailed breakdown of Q-learning components
    fig, ax = plt.subplots(figsize=(12, 6))
    
    # Get detailed breakdown
    detailed_data = {}
    for n in n_values:
        timing_data = parse_timing_statistics(logs_dir / log_files[n])
        filtered_timing = filter_warmup(timing_data, warmup_episodes=100)
        
        detailed_data[n] = {
            'action_selection': np.mean(filtered_timing['action_selection']),
            'q_update': np.mean(filtered_timing['q_update']),
            'replay_push': np.mean(filtered_timing['replay_push']),
            'replay_sample': np.mean(filtered_timing['replay_sample']),
            'target_update': np.mean(filtered_timing['target_update']),
            'env_step': np.mean(filtered_timing['env_step']),
            'env_reset': np.mean(filtered_timing['env_reset']),
            'obs_conversion': np.mean(filtered_timing['obs_conversion']),
            'other_overhead': np.mean(filtered_timing['other_overhead']),
        }
    
    x = np.arange(len(n_values))
    width = 0.10
    
    operations = ['q_update', 'replay_sample', 'action_selection', 'replay_push', 
                  'target_update', 'env_step', 'env_reset', 'obs_conversion', 'other_overhead']
    colors = ['#1f77b4', '#6baed6', '#aec7e8', '#c6dbef', '#9ecae1', 
              '#ff7f0e', '#ffbb78', '#2ca02c', '#98df8a']
    labels = ['Q-Update', 'Replay Sample', 'Action Selection', 'Replay Push', 
              'Target Update', 'Env Step', 'Env Reset', 'Obs Conversion', 'Other']
    
    for i, (op, color, label) in enumerate(zip(operations, colors, labels)):
        values = [detailed_data[n][op] for n in n_values]
        ax.bar(x + (i - 4) * width, values, width, label=label, color=color)
    
    ax.set_xlabel('Network Size (n)', fontsize=12, fontweight='bold')
    ax.set_ylabel('Percentage of Time (%)', fontsize=12, fontweight='bold')
    ax.set_title('Detailed Breakdown of Operation Times', 
                 fontsize=14, fontweight='bold', pad=20)
    ax.set_xticks(x)
    ax.set_xticklabels([f'n={n}' for n in n_values])
    ax.legend(fontsize=9, ncol=2)
    ax.grid(True, alpha=0.3, axis='y')
    
    plt.tight_layout()
    plt.savefig(output_dir / 'time_distribution_detailed.png', dpi=300, bbox_inches='tight')
    print(f"Saved: {output_dir / 'time_distribution_detailed.png'}")
    plt.close()
    
    print("\n✅ Q-Learning time analysis complete!")
    print(f"All outputs saved to: {output_dir}")

if __name__ == '__main__':
    main()

