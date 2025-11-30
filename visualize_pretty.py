#!/usr/bin/env python3
"""Create a clean, beautiful visualization of sorting networks."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from typing import List, Tuple
import numpy as np


def visualize_pretty(comparators: List[Tuple[int, int]], n: int, 
                     save_path: str = "sorting_network_pretty.png",
                     figsize: Tuple[float, float] = None,
                     wire_color: str = '#2c3e50',
                     comparator_color: str = '#3498db',
                     node_color: str = '#e74c3c',
                     bg_color: str = 'white',
                     wire_thickness: float = 2.5,
                     comparator_thickness: float = 4.0,
                     node_size: float = 120,
                     dpi: int = 300):
    """
    Create a beautiful, minimal visualization of a sorting network.
    
    Args:
        comparators: List of (i, j) comparator pairs
        n: Number of inputs
        save_path: Path to save the figure
        figsize: Figure size (width, height). Auto-calculated if None.
        wire_color: Color for the horizontal wires
        comparator_color: Color for the vertical comparator lines
        node_color: Color for the connection nodes
        bg_color: Background color
        wire_thickness: Thickness of wire lines
        comparator_thickness: Thickness of comparator lines
        node_size: Size of the connection nodes
        dpi: DPI for the saved image
    """
    num_comparators = len(comparators)
    
    # Auto-calculate figure size if not provided
    if figsize is None:
        width = max(6, num_comparators * 0.6 + 1)
        height = max(4, n * 0.8 + 0.5)
        figsize = (width, height)
    
    # Create figure with no padding
    fig, ax = plt.subplots(figsize=figsize, facecolor=bg_color)
    ax.set_facecolor(bg_color)
    
    # Calculate spacing
    x_start = 1
    x_end = num_comparators + 1
    y_spacing = 1.0
    
    # Draw wires (horizontal lines) with labels
    for wire in range(n):
        y = (n - wire - 1) * y_spacing
        ax.plot([x_start - 0.5, x_end + 0.5], [y, y], 
                color=wire_color, linewidth=wire_thickness, 
                solid_capstyle='round', zorder=1)
        
        # Add wire label on the left
        ax.text(x_start - 0.7, y, str(wire), 
                ha='right', va='center', 
                fontsize=14, fontweight='bold',
                color=wire_color)
    
    # Draw comparators - evenly spaced
    for comp_idx, comp in enumerate(comparators):
        x = comp_idx + x_start
        
        i, j = comp
        y_top = (n - i - 1) * y_spacing
        y_bottom = (n - j - 1) * y_spacing
        
        # Draw vertical line connecting the two wires
        ax.plot([x, x], [y_top, y_bottom], 
                color=comparator_color, linewidth=comparator_thickness,
                solid_capstyle='round', zorder=2)
        
        # Draw circles at connection points
        ax.scatter(x, y_top, s=node_size, color=node_color, 
                  zorder=3, edgecolors='none')
        ax.scatter(x, y_bottom, s=node_size, color=node_color, 
                  zorder=3, edgecolors='none')
    
    # Remove all axes, labels, ticks, and spines
    ax.set_xlim(x_start - 1.0, x_end + 0.8)
    ax.set_ylim(-0.3, n * y_spacing - 0.7)
    ax.axis('off')
    
    # Remove all padding
    plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
    plt.margins(0, 0)
    
    # Save with tight bounding box
    plt.savefig(save_path, dpi=dpi, bbox_inches='tight', 
                pad_inches=0.05, facecolor=bg_color)
    plt.close()
    
    print(f"✓ Saved visualization to: {save_path}")
    return save_path


# Example: 4-input sorting network (5 comparators - optimal)
def example_n4():
    """Optimal 4-input sorting network."""
    comparators = [
        (0, 1), (2, 3),  # Layer 0
        (0, 2), (1, 3),  # Layer 1
        (1, 2)           # Layer 2
    ]
    n = 4
    
    visualize_pretty(comparators, n, 
                    save_path="sorting_network_n4_pretty.png",
                    figsize=(5, 3),
                    comparator_color='black',
                    node_color='black')


if __name__ == "__main__":
   example_n4()

