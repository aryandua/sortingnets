#!/usr/bin/env python3
"""
Create pie charts showing the breakdown of Q-learning operations.
"""

import re
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from plot_style import setup_plot_style, COLORS

# Apply consistent styling
setup_plot_style()

def parse_timing_statistics(log_path, warmup=100):
    """Parse timing statistics from log file."""
    operations = {
        'action_selection': [],
        'q_update': [],
        'replay_push': [],
        'replay_sample': [],
        'target_update': [],
        'env_step': [],
        'env_reset': [],
        'obs_conversion': [],
        'other_overhead': [],
    }
    
    with open(log_path, 'r') as f:
        lines = f.readlines()
    
    current_episode = None
    in_timing_section = False
    timing_data = {}
    
    for i, line in enumerate(lines):
        episode_match = re.search(r'Episode (\d+)/\d+', line)
        if episode_match:
            if current_episode is not None and current_episode >= warmup and timing_data:
                for key in operations.keys():
                    operations[key].append(timing_data.get(key, 0.0))
                timing_data = {}
            
            current_episode = int(episode_match.group(1))
            in_timing_section = False
            continue
        
        if 'Timing Statistics' in line:
            in_timing_section = True
            continue
        
        if in_timing_section and 'Performance Metrics' in line:
            in_timing_section = False
            continue
        
        if in_timing_section:
            match = re.match(r'(\w+(?:/\w+)?)\s+([\d.]+)\s+([\d.]+)\s+([\d.]+)\s+(\d+)', line)
            if match:
                operation = match.group(1)
                percentage = float(match.group(4))
                
                if operation in operations:
                    timing_data[operation] = percentage
    
    # Last episode
    if current_episode is not None and current_episode >= warmup and timing_data:
        for key in operations.keys():
            operations[key].append(timing_data.get(key, 0.0))
    
    # Compute means
    means = {k: np.mean(v) if v else 0.0 for k, v in operations.items()}
    return means

def main():
    logs_dir = Path('/workspace/adua/sortingnets/logs/success_runs')
    output_dir = Path('/workspace/adua/sortingnets/qlearning_time_analysis')
    
    log_files = {
        12: 'n12_logs_mlpqnet.logs',
        13: 'n13_logs_mlpqnet_hp4.logs',
        14: 'n14_no_dense_rewards_eps_decay7p5m',
    }
    
    # Create pie charts for each n
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, (n, log_file) in enumerate(sorted(log_files.items())):
        log_path = logs_dir / log_file
        means = parse_timing_statistics(log_path)
        
        # Group into categories
        q_learning_ops = {
            'Q-Update': means['q_update'],
            'Replay Sample': means['replay_sample'],
            'Action Selection': means['action_selection'],
            'Replay Push': means['replay_push'],
            'Target Update': means['target_update'],
        }
        
        env_ops = {
            'Env Step': means['env_step'],
            'Env Reset': means['env_reset'],
        }
        
        other_ops = {
            'Obs Conversion': means['obs_conversion'],
            'Overhead': means['other_overhead'],
        }
        
        # Create labels and values
        labels = []
        values = []
        colors = []
        
        # Q-learning operations (standard colors)
        color_idx = 0
        for label, value in q_learning_ops.items():
            if value > 0.5:  # Only show if > 0.5%
                labels.append(label)
                values.append(value)
                colors.append(COLORS[color_idx % len(COLORS)])
                color_idx += 1
        
        # Environment operations (standard colors)
        for label, value in env_ops.items():
            if value > 0.5:
                labels.append(label)
                values.append(value)
                colors.append(COLORS[color_idx % len(COLORS)])
                color_idx += 1
        
        # Other operations (standard colors)
        for label, value in other_ops.items():
            if value > 0.5:
                labels.append(label)
                values.append(value)
                colors.append(COLORS[color_idx % len(COLORS)])
                color_idx += 1
        
        ax = axes[idx]
        wedges, texts, autotexts = ax.pie(values, labels=labels, autopct='%1.1f%%',
                                            colors=colors, startangle=90)
        
        # Make percentage text white
        for autotext in autotexts:
            autotext.set_color('white')
        
        ax.set_title(f'n={n}', pad=20)
    
    fig.suptitle('Time Distribution Breakdown for n=12, 13, 14', y=1.00)
    
    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLORS[0], label='Q-Learning Operations'),
        Patch(facecolor=COLORS[3], label='Environment Operations'),
        Patch(facecolor=COLORS[5], label='Other Operations')
    ]
    fig.legend(handles=legend_elements, loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.05))
    
    plt.tight_layout()
    plt.savefig(output_dir / 'time_distribution_pie_charts.png', dpi=300, 
                bbox_inches='tight', pad_inches=0.3)
    print(f"Saved: {output_dir / 'time_distribution_pie_charts.png'}")
    plt.close()
    
    # Create a single figure showing Q-learning component breakdown
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    
    for idx, (n, log_file) in enumerate(sorted(log_files.items())):
        log_path = logs_dir / log_file
        means = parse_timing_statistics(log_path)
        
        # Focus only on Q-learning components
        q_components = {
            'Q-Update': means['q_update'],
            'Replay Sample': means['replay_sample'],
            'Action Selection': means['action_selection'],
            'Replay Push': means['replay_push'],
            'Target Update': means['target_update'],
        }
        
        # Normalize to show relative proportions within Q-learning
        total = sum(q_components.values())
        normalized = {k: (v/total)*100 if total > 0 else 0 for k, v in q_components.items()}
        
        labels = list(normalized.keys())
        values = list(normalized.values())
        pie_colors = [COLORS[i % len(COLORS)] for i in range(len(values))]
        
        ax = axes[idx]
        wedges, texts, autotexts = ax.pie(values, labels=labels, autopct='%1.1f%%',
                                            colors=pie_colors, startangle=90)
        
        for autotext in autotexts:
            autotext.set_color('white')
        
        ax.set_title(f'n={n}', pad=20)
    
    fig.suptitle('Q-Learning Operations Breakdown (Relative Proportions)', y=1.00)
    
    plt.tight_layout()
    plt.savefig(output_dir / 'qlearning_components_breakdown.png', dpi=300, 
                bbox_inches='tight', pad_inches=0.2)
    print(f"Saved: {output_dir / 'qlearning_components_breakdown.png'}")
    plt.close()
    
    print("\n✅ Pie charts created!")

if __name__ == '__main__':
    main()

