#!/usr/bin/env python3
"""Analyze how state tensor size evolves during execution."""

import matplotlib.pyplot as plt
from sorting_network_env import SortingNetwork
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / 'scripts'))
from plot_style import setup_plot_style, COLORS

# Apply consistent styling
setup_plot_style()

def analyze_state_sizes(n_values=[4, 6, 8, 10, 12, 14]):
    """Track how state tensor size changes over time."""
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    axes = axes.flatten()
    
    for idx, n in enumerate(n_values):
        print(f"\nAnalyzing n={n}")
        env = SortingNetwork(
            visible_n=n,
            dense_reward=False,
            terminal_reward=2.0,
            step_penalty=1.0,
            move_on_factor=10000.0
        )
        env.reset()
        
        state_sizes = []
        step_count = []
        
        # Track state size over multiple steps
        for i in range(100):
            state_sizes.append(len(env.state))
            step_count.append(i)
            
            action = env.action_space.sample()
            obs, reward, done = env.step(action)
            
            if done:
                print(f"  Completed at step {i}, final state size: {len(env.state)}")
                break
        
        # Plot
        axes[idx].plot(step_count, state_sizes, '-', linewidth=2, color=COLORS[idx % len(COLORS)])
        axes[idx].axhline(y=2**n, color=COLORS[2], linestyle='--', label=f'Max (2^{n}={2**n})')
        axes[idx].set_xlabel('Step Number')
        axes[idx].set_ylabel('State Tensor Size')
        axes[idx].set_title(f'n={n}: State Size Evolution')
        axes[idx].grid(True, alpha=0.3)
        axes[idx].legend()
        
        if len(state_sizes) > 0:
            print(f"  Initial: {state_sizes[0]}, Final: {state_sizes[-1]}")
            print(f"  Average: {sum(state_sizes)/len(state_sizes):.1f}")
    
    plt.tight_layout()
    plt.savefig('/workspace/adua/sortingnets/outputs/state_size_evolution.png', dpi=150, bbox_inches='tight')
    print(f"\n✅ Graph saved to /workspace/adua/sortingnets/outputs/state_size_evolution.png")
    plt.show()

if __name__ == "__main__":
    analyze_state_sizes()




