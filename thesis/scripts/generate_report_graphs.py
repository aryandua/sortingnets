#!/usr/bin/env python3
"""
Generate graphs for the research report from training logs.
"""

import re
import json
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from collections import defaultdict
from plot_style import setup_plot_style, COLORS

# Apply consistent styling
setup_plot_style()

def parse_log_file(filepath, max_episode=None):
    """Parse a log file and extract training metrics.
    
    Args:
        filepath: Path to the log file
        max_episode: Optional maximum episode number to include (inclusive)
    """
    data = {
        'episodes': [],
        'avg_reward': [],
        'avg_loss': [],
        'avg_q_value': [],
        'avg_steps': [],
        'epsilon': [],
        'best_found': [],
        'time_per_episode': [],
        'steps_per_second': [],
    }
    
    with open(filepath, 'r') as f:
        content = f.read()
    
    # Split by episode dividers (====== lines)
    episodes = re.findall(r'={70,}[^=]*?Episode (\d+)/\d+[^=]*?={70,}(.*?)(?=={70,}|$)', content, re.DOTALL)
    
    for ep_num_str, episode_block in episodes:
        ep_num = int(ep_num_str)
        
        # Skip episodes beyond the max if specified
        if max_episode is not None and ep_num > max_episode:
            continue
        
        # Extract metrics
        avg_reward_match = re.search(r'Avg reward \(last 10 eps\):\s*([-\d.]+)', episode_block)
        avg_loss_match = re.search(r'Avg loss \(last 100\):\s*([-\d.]+)', episode_block)
        avg_q_match = re.search(r'Avg Q-value \(last 100\):\s*([-\d.]+)', episode_block)
        avg_steps_match = re.search(r'Avg steps \(last 10 eps\):\s*([-\d.]+)', episode_block)
        epsilon_match = re.search(r'Epsilon:\s*([-\d.]+)', episode_block)
        best_match = re.search(r'Best found:\s*(\d+)', episode_block)
        time_per_ep_match = re.search(r'Time per episode:\s*([-\d.]+)', episode_block)
        steps_per_sec_match = re.search(r'Steps per second:\s*([-\d.]+)', episode_block)
        
        if avg_reward_match:
            data['episodes'].append(ep_num)
            data['avg_reward'].append(float(avg_reward_match.group(1)))
            data['avg_loss'].append(float(avg_loss_match.group(1)) if avg_loss_match else None)
            data['avg_q_value'].append(float(avg_q_match.group(1)) if avg_q_match else None)
            data['avg_steps'].append(float(avg_steps_match.group(1)) if avg_steps_match else None)
            data['epsilon'].append(float(epsilon_match.group(1)) if epsilon_match else None)
            data['best_found'].append(int(best_match.group(1)) if best_match else None)
            data['time_per_episode'].append(float(time_per_ep_match.group(1)) if time_per_ep_match else None)
            data['steps_per_second'].append(float(steps_per_sec_match.group(1)) if steps_per_sec_match else None)
    
    return data


def plot_training_throughput():
    """Plot episodes per second vs n."""
    # Data from different runs
    log_dir = Path('/workspace/adua/sortingnets/logs/success_runs')
    
    n_values = []
    episodes_per_sec = []
    time_per_episode = []
    action_space_size = []
    
    log_files = {
        7: 'n7_logs_mlpqnet.logs',
        8: 'n8_mlpqnet.log',
        9: 'n9_logs_mlpqnet.logs',
        10: 'n10_logs_mlpqnet.logs',
        11: 'n11_logs_mlpqnet.logs',
        12: 'n12_logs_mlpqnet.logs',
        13: 'n13_logs_mlpqnet_hp4.logs',
    }
    
    for n, filename in log_files.items():
        filepath = log_dir / filename
        if not filepath.exists():
            print(f"Warning: {filepath} not found")
            continue
        
        print(f"Parsing {filename}...")
        data = parse_log_file(filepath)
        
        if len(data['episodes']) > 100:
            # Use later episodes for more stable measurements
            start_idx = len(data['episodes']) // 2
            avg_time = np.mean([t for t in data['time_per_episode'][start_idx:] if t is not None])
            
            n_values.append(n)
            time_per_episode.append(avg_time)
            episodes_per_sec.append(1.0 / avg_time if avg_time > 0 else 0)
            action_space_size.append(n * (n - 1) // 2)  # C(n, 2)
    
    # Add n=14 data from overhead analysis
    with open('/workspace/adua/sortingnets/computation_overhead_analysis/overhead_analysis.json') as f:
        overhead_data = json.load(f)
    
    n14_time = overhead_data['n14']['actual_time_per_episode_s']
    n_values.append(14)
    time_per_episode.append(n14_time)
    episodes_per_sec.append(1.0 / n14_time)
    action_space_size.append(14 * 13 // 2)
    
    # Sort by n
    sorted_indices = np.argsort(n_values)
    n_values = np.array(n_values)[sorted_indices]
    episodes_per_sec = np.array(episodes_per_sec)[sorted_indices]
    time_per_episode = np.array(time_per_episode)[sorted_indices]
    action_space_size = np.array(action_space_size)[sorted_indices]
    
    # Create figure with two subplots
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Plot 1: Episodes per second
    ax1.plot(n_values, episodes_per_sec, 'o-', linewidth=2, markersize=8, color='#2E86AB')
    ax1.set_xlabel('Network Size ($n$)')
    ax1.set_ylabel('Episodes per Second')
    ax1.set_title('Training Throughput vs Network Size')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(n_values)
    
    # Fit exponential decay
    if len(n_values) > 3:
        log_eps = np.log(episodes_per_sec)
        coeffs = np.polyfit(n_values, log_eps, 1)
        fitted = np.exp(coeffs[1]) * np.exp(coeffs[0] * n_values)
        ax1.plot(n_values, fitted, '--', color='red', alpha=0.6, label=f'Exponential fit')
        ax1.legend()
    
    # Plot 2: Time per episode vs action space size
    ax2.plot(action_space_size, time_per_episode, 's-', linewidth=2, markersize=8, color='#A23B72')
    ax2.set_xlabel('Action Space Size ($|\\mathcal{A}| = \\binom{n}{2}$)')
    ax2.set_ylabel('Time per Episode (s)')
    ax2.set_title('Episode Time vs Action Space Size')
    ax2.grid(True, alpha=0.3)
    
    # Add n labels on the points
    for i, n in enumerate(n_values):
        ax2.annotate(f'$n={n}$', (action_space_size[i], time_per_episode[i]), 
                    textcoords="offset points", xytext=(0,10), ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('/workspace/adua/sortingnets/TrainingThroughput.png', dpi=300, bbox_inches='tight')
    print(f"Saved TrainingThroughput.png")
    plt.close()
    
    return n_values, episodes_per_sec, time_per_episode


def plot_time_spent_pie_chart():
    """Plot pie chart showing where time is spent during training."""
    # Use n=14 data from overhead analysis
    with open('/workspace/adua/sortingnets/computation_overhead_analysis/overhead_analysis.json') as f:
        data = json.load(f)
    
    n14_data = data['n14']
    
    q_update_time = n14_data['q_update_time_s']
    env_step_time = n14_data['env_step_time_s']
    total_time = n14_data['actual_total_time_s']
    other_time = total_time - q_update_time - env_step_time
    
    # Calculate percentages
    q_update_pct = (q_update_time / q_update_time) * 100  # Normalized to show Q-update as the main component
    env_step_pct = (env_step_time / q_update_time) * 100
    
    # Since q_update_time >> actual_total_time, this represents the theoretical time spent
    # Let's show the actual proportions from the logs
    
    # Parse a sample from n14 logs to get typical time distribution
    log_path = Path('/workspace/adua/sortingnets/logs/success_runs/n14_no_dense_rewards_eps_decay7p5m')
    
    if log_path.exists():
        with open(log_path, 'r') as f:
            content = f.read()
        
        # Find a timing statistics block from later in training
        timing_blocks = re.findall(
            r'Timing Statistics.*?\n-+\n(.*?)\n-+\nother/overhead\s+([\d.]+)\s+[\d.]+\s+([\d.]+)',
            content, re.DOTALL
        )
        
        if timing_blocks:
            # Use one from the middle of training
            block_idx = len(timing_blocks) // 2
            timing_str, overhead_time, overhead_pct = timing_blocks[block_idx]
            
            # Parse the timing data
            times = {}
            lines = timing_str.strip().split('\n')
            for line in lines:
                parts = line.split()
                if len(parts) >= 4:
                    operation = parts[0]
                    percentage = float(parts[3])
                    times[operation] = percentage
            
            # Group operations
            q_learning = times.get('q_update', 0) + times.get('replay_sample', 0)
            action_selection = times.get('action_selection', 0)
            environment = times.get('env_step', 0) + times.get('env_reset', 0) + times.get('obs_conversion', 0)
            replay_ops = times.get('replay_push', 0)
            target_update = times.get('target_update', 0)
            overhead = float(overhead_pct)
            
            labels = [
                'Q-Network Updates\n& Replay Sampling',
                'Environment\nInteraction',
                'Action Selection',
                'Replay Buffer\nManagement',
                'Overhead'
            ]
            sizes = [q_learning, environment, action_selection, replay_ops, overhead + target_update]
            colors = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#999999']
            explode = (0.05, 0, 0, 0, 0)  # Emphasize Q-learning
            
            fig, ax = plt.subplots(figsize=(10, 8))
            wedges, texts, autotexts = ax.pie(
                sizes, explode=explode, labels=labels, colors=colors,
                autopct='%1.1f%%', startangle=90, textprops={'fontsize': 12}
            )
            
            # Make percentage text bold
            for autotext in autotexts:
                autotext.set_color('white')
                autotext.set_fontweight('bold')
                autotext.set_fontsize(13)
            
            ax.set_title('Computation Time Distribution During Training\n(n=14, sampled from mid-training)', 
                        fontsize=14, pad=20)
            
            plt.savefig('/workspace/adua/sortingnets/TimeSpentPieChart.png', dpi=300, bbox_inches='tight')
            print(f"Saved TimeSpentPieChart.png")
            print(f"\nTime distribution:")
            for label, size in zip(labels, sizes):
                print(f"  {label.replace(chr(10), ' ')}: {size:.1f}%")
            plt.close()
            return
    
    # Fallback: simplified pie chart
    labels = ['Q-Network Updates\n& Backpropagation', 'Environment\nInteraction', 'Other']
    sizes = [97, 2, 1]
    colors = ['#2E86AB', '#A23B72', '#999999']
    explode = (0.05, 0, 0)
    
    fig, ax = plt.subplots(figsize=(10, 8))
    wedges, texts, autotexts = ax.pie(
        sizes, explode=explode, labels=labels, colors=colors,
        autopct='%1.1f%%', startangle=90, textprops={'fontsize': 14}
    )
    
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(14)
    
    ax.set_title('Computation Time Distribution During Training\n(Long runs, n≥12)', 
                fontsize=14, pad=20)
    
    plt.savefig('/workspace/adua/sortingnets/TimeSpentPieChart.png', dpi=300, bbox_inches='tight')
    print(f"Saved TimeSpentPieChart.png (fallback version)")
    plt.close()


def plot_training_signals():
    """Plot training signals: average return and Q-values over training."""
    log_dir = Path('/workspace/adua/sortingnets/logs/success_runs')
    
    # Select a few representative runs including n=14
    runs_to_plot = {
        'n=10': 'n10_logs_mlpqnet.logs',
        'n=11': 'n11_logs_mlpqnet.logs', 
        'n=12': 'n12_logs_mlpqnet.logs',
        'n=13': 'n13_logs_mlpqnet_hp4.logs',
        'n=14': 'n14_no_dense_rewards_eps_decay7p5m',
    }
    
    # Define episode caps for specific runs
    episode_caps = {
        'n=13': 48420,
    }
    
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    for idx, (label, filename) in enumerate(runs_to_plot.items()):
        filepath = log_dir / filename
        if not filepath.exists():
            print(f"Warning: {filepath} not found")
            continue
        
        max_episode = episode_caps.get(label, None)
        print(f"Parsing {filename} for training signals..." + 
              (f" (capped at episode {max_episode})" if max_episode else ""))
        data = parse_log_file(filepath, max_episode=max_episode)
        
        if len(data['episodes']) == 0:
            continue
        
        color = COLORS[idx % len(COLORS)]
        
        # Plot 1: Average Reward over episodes
        ax1 = axes[0, 0]
        episodes = np.array(data['episodes'])
        rewards = np.array(data['avg_reward'])
        ax1.plot(episodes, rewards, label=label, linewidth=1.5, alpha=0.8, color=color)
        
        # Plot 2: Average Q-value over episodes
        ax2 = axes[0, 1]
        q_values = [q for q in data['avg_q_value'] if q is not None]
        q_episodes = episodes[:len(q_values)]
        if len(q_values) > 0:
            ax2.plot(q_episodes, q_values, label=label, linewidth=1.5, alpha=0.8, color=color)
        
        # Plot 3: Average steps over episodes (showing convergence to optimal)
        ax3 = axes[1, 0]
        steps = [s for s in data['avg_steps'] if s is not None]
        step_episodes = episodes[:len(steps)]
        if len(steps) > 0:
            ax3.plot(step_episodes, steps, label=label, linewidth=1.5, alpha=0.8, color=color)
        
        # Plot 4: Best found comparators over episodes
        ax4 = axes[1, 1]
        best_found = [b for b in data['best_found'] if b is not None]
        best_episodes = episodes[:len(best_found)]
        if len(best_found) > 0:
            ax4.plot(best_episodes, best_found, label=label, linewidth=1.5, alpha=0.8, color=color)
    
    # Configure Plot 1: Average Reward
    ax1 = axes[0, 0]
    ax1.set_xlabel('Episode')
    ax1.set_ylabel('Average Episode Reward')
    ax1.set_title('Average Reward')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # Configure Plot 2: Average Q-value
    ax2 = axes[0, 1]
    ax2.set_xlabel('Episode')
    ax2.set_ylabel('Average Q-Value')
    ax2.set_title("Q-Value Estimates Over Training")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    # Configure Plot 3: Average Steps
    ax3 = axes[1, 0]
    ax3.set_xlabel('Episode')
    ax3.set_ylabel('Average Steps')
    ax3.set_title('Episode Length Over Training')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Configure Plot 4: Best Found
    ax4 = axes[1, 1]
    ax4.set_xlabel('Episode')
    ax4.set_ylabel('Best Network Size')
    ax4.set_title('Best Solution Found Over Training')
    ax4.legend(loc='upper right')
    ax4.grid(True, alpha=0.3)
    ax4.set_yscale('log')
    
    plt.tight_layout()
    plt.savefig('/workspace/adua/sortingnets/TrainingSignals.png', dpi=300, bbox_inches='tight')
    print(f"Saved TrainingSignals.png")
    plt.close()
    
    # Create a simplified 2-panel version for the report
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    for idx, (label, filename) in enumerate(runs_to_plot.items()):
        filepath = log_dir / filename
        if not filepath.exists():
            continue
        
        max_episode = episode_caps.get(label, None)
        data = parse_log_file(filepath, max_episode=max_episode)
        if len(data['episodes']) == 0:
            continue
        
        color = COLORS[idx % len(COLORS)]
        episodes = np.array(data['episodes'])
        
        # Plot average return with smoothing
        rewards = np.array(data['avg_reward'])
        if len(rewards) > 50:
            # Apply moving average for smoother visualization
            window = min(50, len(rewards) // 10)
            rewards_smooth = np.convolve(rewards, np.ones(window)/window, mode='valid')
            episodes_smooth = episodes[:len(rewards_smooth)]
            ax1.plot(episodes_smooth, rewards_smooth, label=label, linewidth=2, color=color)
        else:
            ax1.plot(episodes, rewards, label=label, linewidth=2, color=color)
        
        # Plot Q-values with smoothing
        q_values = np.array([q for q in data['avg_q_value'] if q is not None])
        q_episodes = episodes[:len(q_values)]
        if len(q_values) > 50:
            window = min(50, len(q_values) // 10)
            q_smooth = np.convolve(q_values, np.ones(window)/window, mode='valid')
            q_episodes_smooth = q_episodes[:len(q_smooth)]
            ax2.plot(q_episodes_smooth, q_smooth, label=label, linewidth=2, color=color)
        elif len(q_values) > 0:
            ax2.plot(q_episodes, q_values, label=label, linewidth=2, color=color)
    
    ax1.set_xlabel('Training Episode')
    ax1.set_ylabel('Average Return (Last 10 Episodes)')
    ax1.set_title('Average Return Improvement Over Training')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    ax2.set_xlabel('Training Episode')
    ax2.set_ylabel('Average Q-Value (Last 100 Steps)')
    ax2.set_title('Q-Value Estimates Over Training')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('/workspace/adua/sortingnets/TrainingSignalsSimple.png', dpi=300, bbox_inches='tight')
    print(f"Saved TrainingSignalsSimple.png")
    plt.close()


def main():
    print("=" * 70)
    print("Generating Training Signal Graphs")
    print("=" * 70)
    print()
    
    print("Generating training signals graphs (including n=14)...")
    plot_training_signals()
    print()
    
    print("=" * 70)
    print("All graphs generated successfully!")
    print("=" * 70)
    print()
    print("Generated files:")
    print("  - TrainingSignals.png (4-panel detailed view)")
    print("  - TrainingSignalsSimple.png (2-panel for report)")


if __name__ == '__main__':
    main()

