#!/usr/bin/env python3
"""Visualize sorting networks as diagrams."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Tuple


def visualize_network_ascii(comparators: List[Tuple[int, int]], n: int, max_width: int = 120):
    """
    Create an ASCII art visualization of a sorting network.
    
    Args:
        comparators: List of (i, j) comparator pairs
        n: Number of inputs
        max_width: Maximum width of the diagram
    """
    # Calculate layout - group comparators that don't overlap
    layers = []
    for comp in comparators:
        # Find the first layer where this comparator can be placed
        placed = False
        for layer in layers:
            # Check if this comparator conflicts with any in the layer
            conflicts = False
            for existing in layer:
                # Comparators conflict if they share any wire
                if comp[0] in existing or comp[1] in existing:
                    conflicts = True
                    break
            
            if not conflicts:
                layer.append(comp)
                placed = True
                break
        
        if not placed:
            layers.append([comp])
    
    # Build the ASCII diagram
    print(f"\n{'='*70}")
    print(f"Sorting Network: {n} inputs, {len(comparators)} comparators, {len(layers)} layers")
    print(f"{'='*70}\n")
    
    # Draw header with layer numbers
    header = " " * 4
    for layer_idx in range(len(layers)):
        header += f"{layer_idx % 10}"
    print(header)
    print("    " + "-" * len(layers))
    
    # Draw each wire
    for wire in range(n):
        line = f"{wire:2d} |"
        
        for layer in layers:
            # Check if this wire is involved in any comparator in this layer
            is_top = any(comp[0] == wire for comp in layer)
            is_bottom = any(comp[1] == wire for comp in layer)
            is_middle = any(comp[0] < wire < comp[1] for comp in layer)
            
            if is_top:
                line += "●"
            elif is_bottom:
                line += "●"
            elif is_middle:
                line += "│"
            else:
                line += "─"
        
        print(line)
    
    print()
    
    # Print comparator details
    print("Comparators by layer:")
    for layer_idx, layer in enumerate(layers):
        comps_str = ", ".join([f"({c[0]},{c[1]})" for c in layer])
        print(f"  Layer {layer_idx:2d}: {comps_str}")
    
    print(f"\n{'='*70}\n")


def visualize_network_matplotlib(comparators: List[Tuple[int, int]], n: int, 
                                  title: str = "Sorting Network",
                                  save_path: str = None,
                                  show: bool = True,
                                  figsize: Tuple[int, int] = None):
    """
    Create a matplotlib visualization of a sorting network.
    
    Args:
        comparators: List of (i, j) comparator pairs
        n: Number of inputs
        title: Title for the plot
        save_path: Optional path to save the figure
        show: Whether to display the figure
        figsize: Figure size (width, height). Auto-calculated if None.
    """
    # Calculate layout - group comparators that don't overlap
    layers = []
    for comp in comparators:
        placed = False
        for layer in layers:
            conflicts = False
            for existing in layer:
                # Comparators conflict if they share any wire
                if comp[0] in existing or comp[1] in existing:
                    conflicts = True
                    break
            
            if not conflicts:
                layer.append(comp)
                placed = True
                break
        
        if not placed:
            layers.append([comp])
    
    num_layers = len(layers)
    
    # Auto-calculate figure size if not provided
    if figsize is None:
        width = max(12, min(24, num_layers * 0.5 + 4))
        height = max(6, min(16, n * 0.4 + 2))
        figsize = (width, height)
    
    # Create figure
    fig, ax = plt.subplots(figsize=figsize)
    
    # Draw wires (horizontal lines)
    for wire in range(n):
        ax.plot([0, num_layers + 1], [n - wire - 1, n - wire - 1], 
                'k-', linewidth=1.5, alpha=0.3, zorder=1)
        # Label wires
        ax.text(-0.3, n - wire - 1, f'{wire}', 
                ha='right', va='center', fontsize=10, fontweight='bold')
    
    # Draw comparators
    for layer_idx, layer in enumerate(layers):
        # Spread comparators within a layer horizontally
        num_comps_in_layer = len(layer)
        layer_width = 0.6  # Total width to spread comparators across
        
        for comp_idx, comp in enumerate(layer):
            # Calculate x position with horizontal offset within the layer
            if num_comps_in_layer == 1:
                x = layer_idx + 1
            else:
                # Spread evenly across the layer width
                offset = (comp_idx - (num_comps_in_layer - 1) / 2) * (layer_width / num_comps_in_layer)
                x = layer_idx + 1 + offset
            
            i, j = comp
            y_top = n - i - 1
            y_bottom = n - j - 1
            
            # Draw vertical line connecting the two wires
            ax.plot([x, x], [y_top, y_bottom], 
                    'b-', linewidth=3, alpha=0.7, zorder=2)
            
            # Draw circles at connection points
            ax.plot(x, y_top, 'bo', markersize=8, zorder=3)
            ax.plot(x, y_bottom, 'bo', markersize=8, zorder=3)
    
    # Formatting
    ax.set_xlim(-0.5, num_layers + 1.5)
    ax.set_ylim(-0.5, n - 0.5)
    ax.set_aspect('equal', adjustable='box')
    
    # Add grid for layers
    for layer_idx in range(num_layers + 1):
        ax.axvline(layer_idx + 0.5, color='gray', linestyle=':', alpha=0.3, linewidth=0.5)
    
    # Labels and title
    ax.set_xlabel('Layer', fontsize=12, fontweight='bold')
    ax.set_ylabel('Wire', fontsize=12, fontweight='bold')
    ax.set_title(f'{title}\n{n} inputs, {len(comparators)} comparators, {num_layers} layers', 
                 fontsize=14, fontweight='bold', pad=20)
    
    # Set x-axis ticks to show layer numbers
    ax.set_xticks(range(1, num_layers + 1))
    ax.set_xticklabels(range(num_layers))
    
    # Remove y-axis ticks (we have labels on the left)
    ax.set_yticks([])
    
    # Add a legend
    comparator_patch = mpatches.Patch(color='blue', label='Comparator', alpha=0.7)
    ax.legend(handles=[comparator_patch], loc='upper right', fontsize=10)
    
    plt.tight_layout()
    
    # Save if requested
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved visualization to: {save_path}")
    
    # Show if requested
    if show:
        plt.show()
    
    return fig, ax


def visualize_from_checkpoint(checkpoint_path: str, output_path: str = None, 
                              show_ascii: bool = True, show_plot: bool = True):
    """
    Load a checkpoint and visualize its best solution.
    
    Args:
        checkpoint_path: Path to checkpoint file
        output_path: Optional path to save the matplotlib figure
        show_ascii: Whether to show ASCII visualization
        show_plot: Whether to show matplotlib visualization
    """
    import torch
    
    print(f"Loading checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location='cpu')
    
    n = ckpt.get('assumed_n', ckpt.get('n', 14))
    best_actions = ckpt.get('best_actions', [])
    best_found = ckpt.get('best_found', len(best_actions))
    episode = ckpt.get('episode', 'unknown')
    
    print(f"\nCheckpoint Info:")
    print(f"  Episode: {episode}")
    print(f"  n: {n}")
    print(f"  Best found: {best_found} comparators")
    
    if not best_actions:
        print("\nNo best actions found in checkpoint!")
        return
    
    if show_ascii:
        visualize_network_ascii(best_actions, n)
    
    if show_plot:
        title = f"Best Sorting Network (Episode {episode})"
        fig, ax = visualize_network_matplotlib(
            best_actions, n, title=title, 
            save_path=output_path, show=True
        )
        return fig, ax


def compare_networks(networks: List[Tuple[str, List[Tuple[int, int]]]], n: int,
                     save_path: str = None, show: bool = True):
    """
    Compare multiple sorting networks side by side.
    
    Args:
        networks: List of (name, comparators) tuples
        n: Number of inputs
        save_path: Optional path to save the figure
        show: Whether to display the figure
    """
    num_networks = len(networks)
    
    # Create subplots
    fig, axes = plt.subplots(1, num_networks, figsize=(8 * num_networks, max(6, n * 0.4 + 2)))
    
    if num_networks == 1:
        axes = [axes]
    
    for idx, (name, comparators) in enumerate(networks):
        ax = axes[idx]
        
        # Calculate layers for this network
        layers = []
        for comp in comparators:
            placed = False
            for layer in layers:
                conflicts = False
                for existing in layer:
                    # Comparators conflict if they share any wire
                    if comp[0] in existing or comp[1] in existing:
                        conflicts = True
                        break
                
                if not conflicts:
                    layer.append(comp)
                    placed = True
                    break
            
            if not placed:
                layers.append([comp])
        
        num_layers = len(layers)
        
        # Draw wires
        for wire in range(n):
            ax.plot([0, num_layers + 1], [n - wire - 1, n - wire - 1], 
                    'k-', linewidth=1.5, alpha=0.3, zorder=1)
            ax.text(-0.3, n - wire - 1, f'{wire}', 
                    ha='right', va='center', fontsize=9, fontweight='bold')
        
        # Draw comparators
        for layer_idx, layer in enumerate(layers):
            # Spread comparators within a layer horizontally
            num_comps_in_layer = len(layer)
            layer_width = 0.6  # Total width to spread comparators across
            
            for comp_idx, comp in enumerate(layer):
                # Calculate x position with horizontal offset within the layer
                if num_comps_in_layer == 1:
                    x = layer_idx + 1
                else:
                    # Spread evenly across the layer width
                    offset = (comp_idx - (num_comps_in_layer - 1) / 2) * (layer_width / num_comps_in_layer)
                    x = layer_idx + 1 + offset
                
                i, j = comp
                y_top = n - i - 1
                y_bottom = n - j - 1
                ax.plot([x, x], [y_top, y_bottom], 'b-', linewidth=3, alpha=0.7, zorder=2)
                ax.plot(x, y_top, 'bo', markersize=8, zorder=3)
                ax.plot(x, y_bottom, 'bo', markersize=8, zorder=3)
        
        # Formatting
        ax.set_xlim(-0.5, num_layers + 1.5)
        ax.set_ylim(-0.5, n - 0.5)
        ax.set_aspect('equal', adjustable='box')
        ax.set_xlabel('Layer', fontsize=11, fontweight='bold')
        if idx == 0:
            ax.set_ylabel('Wire', fontsize=11, fontweight='bold')
        ax.set_title(f'{name}\n{len(comparators)} comparators, {num_layers} layers', 
                     fontsize=12, fontweight='bold')
        ax.set_xticks(range(1, num_layers + 1))
        ax.set_xticklabels(range(num_layers))
        ax.set_yticks([])
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Saved comparison to: {save_path}")
    
    if show:
        plt.show()
    
    return fig, axes


def main():
    """Demo of the visualization functions."""
    import sys
    
    if len(sys.argv) > 1:
        # Visualize from checkpoint
        checkpoint_path = sys.argv[1]
        output_path = sys.argv[2] if len(sys.argv) > 2 else None
        
        visualize_from_checkpoint(checkpoint_path, output_path=output_path)
    else:
        # Demo with a small example network
        print("Demo: Visualizing a sorting network for n=6 (12 comparators)")
        
        # Example: Optimal 6-input sorting network (12 comparators)
        example_network = [
            (0, 5), (1, 3), (2, 4),
            (1, 2), (3, 4), (0, 3),
            (2, 5), (0, 1), (2, 3),
            (4, 5), (1, 2), (3, 4)
        ]
        n = 6
        
        # ASCII visualization
        visualize_network_ascii(example_network, n)
        
        # Matplotlib visualization
        visualize_network_matplotlib(example_network, n, title="Example: 6-Input Sorting Network")
        
        print("\nUsage:")
        print("  python3 visualize_network.py <checkpoint_path> [output_path]")
        print("\nExample:")
        print("  python3 visualize_network.py checkpoints/checkpoint_ep51000.pt network.png")


if __name__ == "__main__":
    main()

