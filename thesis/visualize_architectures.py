#!/usr/bin/env python3
"""Visualize the different Q-Network architectures."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

def create_box(ax, x, y, width, height, text, color='lightblue', fontsize=11, bold=False):
    """Create a box with text."""
    box = FancyBboxPatch(
        (x - width/2, y - height/2), width, height,
        boxstyle="round,pad=0.05", 
        edgecolor='black', facecolor=color, linewidth=2
    )
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize, 
            weight=weight, wrap=True)

def create_arrow(ax, x1, y1, x2, y2, label='', labelpos='right'):
    """Create an arrow between two points."""
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle='->', mutation_scale=20, linewidth=2,
        color='black', shrinkA=0, shrinkB=0
    )
    ax.add_patch(arrow)
    if label:
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        offset = 0.15 if labelpos == 'right' else -0.15
        ax.text(mid_x + offset, mid_y, label, ha='center', va='center',
                fontsize=9, bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

def visualize_qnetwork(ax):
    """Visualize simple QNetwork (mean pooling)."""
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.5, 5.5)
    ax.axis('off')
    ax.set_title('QNetwork\n(Mean Pooling)', fontsize=14, fontweight='bold', pad=20)
    
    # Input
    create_box(ax, 1, 5, 1.2, 0.4, 'States [B, L]', color='#FFE5E5', fontsize=10, bold=True)
    create_arrow(ax, 1, 4.8, 1, 4.3)
    
    # Embedding
    create_box(ax, 1, 4, 1.2, 0.5, 'Embedding\n2^n → embed_dim', color='#E5F5FF')
    create_arrow(ax, 1, 3.75, 1, 3.3)
    ax.text(1.7, 3.5, '[B, L, D]', fontsize=8, style='italic', color='gray')
    
    # Masking
    create_box(ax, 1, 3, 1.2, 0.5, 'Apply Mask\n(padding)', color='#FFF5E5')
    create_arrow(ax, 1, 2.75, 1, 2.3)
    
    # Mean pooling
    create_box(ax, 1, 2, 1.2, 0.5, 'Mean Pool\n(sum / length)', color='#E5FFE5', bold=True)
    create_arrow(ax, 1, 1.75, 1, 1.3)
    ax.text(1.7, 1.5, '[B, D]', fontsize=8, style='italic', color='gray')
    
    # Linear projection
    create_box(ax, 1, 1, 1.2, 0.5, 'Linear\nD → actions', color='#F5E5FF')
    create_arrow(ax, 1, 0.75, 1, 0.3)
    
    # Output
    create_box(ax, 1, 0, 1.2, 0.4, 'Q-values [B, A]', color='#FFE5E5', fontsize=10, bold=True)
    
    # Add info box
    ax.text(1, -0.7, 'Simplest: Direct pooling', ha='center', 
            fontsize=9, style='italic', color='darkblue',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

def visualize_attention_qnetwork(ax):
    """Visualize AttentionQNetwork."""
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.5, 5.5)
    ax.axis('off')
    ax.set_title('AttentionQNetwork\n(Single Attention)', fontsize=14, fontweight='bold', pad=20)
    
    # Input
    create_box(ax, 1, 5, 1.2, 0.4, 'States [B, L]', color='#FFE5E5', fontsize=10, bold=True)
    create_arrow(ax, 1, 4.8, 1, 4.3)
    
    # Embedding
    create_box(ax, 1, 4, 1.2, 0.5, 'Embedding\n2^n → embed_dim', color='#E5F5FF')
    create_arrow(ax, 1, 3.75, 0.5, 3.0)
    create_arrow(ax, 1, 3.75, 1.5, 3.0)
    
    # K and V projections (side by side)
    create_box(ax, 0.5, 2.7, 0.7, 0.4, 'K proj', color='#FFE5E5')
    create_box(ax, 1.5, 2.7, 0.7, 0.4, 'V proj', color='#FFE5E5')
    
    # Learnable Q
    create_box(ax, 1, 1.8, 1.0, 0.4, 'Learnable Q\nvector', color='#FFFFE5', bold=True)
    
    # Arrows to attention
    create_arrow(ax, 0.5, 2.5, 0.7, 2.1)
    create_arrow(ax, 1.5, 2.5, 1.3, 2.1)
    create_arrow(ax, 1, 1.6, 1, 2.1)
    
    # Multi-head attention
    create_box(ax, 1, 2.3, 1.4, 0.5, 'Multi-Head\nAttention', color='#E5FFE5', bold=True)
    create_arrow(ax, 1, 2.05, 1, 1.6)
    
    ax.text(1.8, 1.8, '[B, 1, D]', fontsize=8, style='italic', color='gray')
    
    # Linear projection
    create_box(ax, 1, 1.3, 1.2, 0.5, 'Linear\nD → actions', color='#F5E5FF')
    create_arrow(ax, 1, 1.05, 1, 0.55)
    
    # Output
    create_box(ax, 1, 0.25, 1.2, 0.4, 'Q-values [B, A]', color='#FFE5E5', fontsize=10, bold=True)
    
    # Add info box
    ax.text(1, -0.5, 'Single attention query', ha='center', 
            fontsize=9, style='italic', color='darkblue',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

def visualize_mlp_qnetwork(ax):
    """Visualize MLPQNetwork."""
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.5, 6.5)
    ax.axis('off')
    ax.set_title('MLPQNetwork\n(Mean Pool + MLP)', fontsize=14, fontweight='bold', pad=20)
    
    # Input
    create_box(ax, 1, 6, 1.2, 0.4, 'States [B, L]', color='#FFE5E5', fontsize=10, bold=True)
    create_arrow(ax, 1, 5.8, 1, 5.3)
    
    # Embedding
    create_box(ax, 1, 5, 1.2, 0.5, 'Embedding\n2^n → embed_dim', color='#E5F5FF')
    create_arrow(ax, 1, 4.75, 1, 4.3)
    
    # Masking
    create_box(ax, 1, 4, 1.2, 0.5, 'Apply Mask\n(padding)', color='#FFF5E5')
    create_arrow(ax, 1, 3.75, 1, 3.3)
    
    # Mean pooling
    create_box(ax, 1, 3, 1.2, 0.5, 'Mean Pool\n(sum / length)', color='#E5FFE5', bold=True)
    create_arrow(ax, 1, 2.75, 1, 2.3)
    ax.text(1.7, 2.5, '[B, D]', fontsize=8, style='italic', color='gray')
    
    # MLP layers
    create_box(ax, 1, 2, 1.2, 0.5, 'MLP Layer 1\n+ ReLU', color='#FFE5F5')
    create_arrow(ax, 1, 1.75, 1, 1.3)
    
    create_box(ax, 1, 1, 1.2, 0.5, 'MLP Layer 2\n+ ReLU', color='#FFE5F5')
    create_arrow(ax, 1, 0.75, 1, 0.3)
    
    ax.text(0.1, 1.5, '...', fontsize=16, style='italic', color='gray')
    
    # Linear projection
    create_box(ax, 1, -0.0, 1.2, 0.5, 'Linear\nhidden → actions', color='#F5E5FF')
    create_arrow(ax, 1, -0.25, 1, -0.7)
    
    # Output
    create_box(ax, 1, -1.0, 1.2, 0.4, 'Q-values [B, A]', color='#FFE5E5', fontsize=10, bold=True)
    
    # Add info box
    ax.text(1, -1.7, 'Deep feature extraction', ha='center', 
            fontsize=9, style='italic', color='darkblue',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

def visualize_transformer_qnetwork(ax):
    """Visualize TransformerQNetwork."""
    ax.set_xlim(-0.5, 2.5)
    ax.set_ylim(-0.5, 6.5)
    ax.axis('off')
    ax.set_title('TransformerQNetwork\n(Full Transformer)', fontsize=14, fontweight='bold', pad=20)
    
    # Input
    create_box(ax, 1, 6, 1.2, 0.4, 'States [B, L]', color='#FFE5E5', fontsize=10, bold=True)
    create_arrow(ax, 1, 5.8, 1, 5.3)
    
    # Embedding
    create_box(ax, 1, 5, 1.2, 0.5, 'Embedding\n2^n → embed_dim', color='#E5F5FF')
    create_arrow(ax, 1, 4.75, 1, 4.3)
    ax.text(1.7, 4.5, '[B, L, D]', fontsize=8, style='italic', color='gray')
    
    # Transformer layers
    create_box(ax, 1, 4, 1.4, 0.5, 'TransformerEncoder\nLayer 1', color='#E5FFE5')
    ax.text(1.8, 4, '(MHA + FFN)', fontsize=7, style='italic', color='gray')
    create_arrow(ax, 1, 3.75, 1, 3.3)
    
    create_box(ax, 1, 3, 1.4, 0.5, 'TransformerEncoder\nLayer 2', color='#E5FFE5')
    create_arrow(ax, 1, 2.75, 1, 2.3)
    
    ax.text(0.1, 2.6, '...', fontsize=16, style='italic', color='gray')
    
    create_box(ax, 1, 2, 1.4, 0.5, 'TransformerEncoder\nLayer N', color='#E5FFE5')
    create_arrow(ax, 1, 1.75, 1, 1.3)
    ax.text(1.8, 1.5, '[B, L, D]', fontsize=8, style='italic', color='gray')
    
    # Mean pooling
    create_box(ax, 1, 1, 1.2, 0.5, 'Mean Pool\n(masked)', color='#FFF5E5', bold=True)
    create_arrow(ax, 1, 0.75, 1, 0.3)
    ax.text(1.7, 0.5, '[B, D]', fontsize=8, style='italic', color='gray')
    
    # Linear projection
    create_box(ax, 1, 0, 1.2, 0.5, 'Linear\nD → actions', color='#F5E5FF')
    create_arrow(ax, 1, -0.25, 1, -0.7)
    
    # Output
    create_box(ax, 1, -1.0, 1.2, 0.4, 'Q-values [B, A]', color='#FFE5E5', fontsize=10, bold=True)
    
    # Add info box
    ax.text(1, -1.7, 'Full self-attention', ha='center', 
            fontsize=9, style='italic', color='darkblue',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.7))

# Create the figure
fig, axes = plt.subplots(1, 4, figsize=(20, 10))

visualize_qnetwork(axes[0])
visualize_attention_qnetwork(axes[1])
visualize_mlp_qnetwork(axes[2])
visualize_transformer_qnetwork(axes[3])

plt.suptitle('Q-Network Architectures for Sorting Network RL', 
             fontsize=18, fontweight='bold', y=0.98)

# Add legend at bottom
legend_text = (
    "Legend: B=batch, L=sequence length, D=embed_dim, A=action_space\n"
    "All networks: States → Embeddings → Processing → Linear → Q-values"
)
fig.text(0.5, 0.02, legend_text, ha='center', fontsize=11, 
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

plt.tight_layout(rect=[0, 0.05, 1, 0.96])
plt.savefig('/workspace/adua/sortingnets/outputs/qnetwork_architectures.png', 
            dpi=200, bbox_inches='tight')
print("✅ Combined architecture diagram saved to outputs/qnetwork_architectures.png")

plt.show()




