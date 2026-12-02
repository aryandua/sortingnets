#!/usr/bin/env python3
"""Create individual detailed architecture diagrams."""

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
import numpy as np

def create_box(ax, x, y, width, height, text, color='lightblue', fontsize=12, bold=False, multiline=False):
    """Create a box with text."""
    box = FancyBboxPatch(
        (x - width/2, y - height/2), width, height,
        boxstyle="round,pad=0.1", 
        edgecolor='black', facecolor=color, linewidth=2.5
    )
    ax.add_patch(box)
    weight = 'bold' if bold else 'normal'
    ax.text(x, y, text, ha='center', va='center', fontsize=fontsize, 
            weight=weight, wrap=True)

def create_arrow(ax, x1, y1, x2, y2, label='', labelpos='right', style='->'):
    """Create an arrow between two points."""
    arrow = FancyArrowPatch(
        (x1, y1), (x2, y2),
        arrowstyle=style, mutation_scale=25, linewidth=2.5,
        color='black', shrinkA=0, shrinkB=0
    )
    ax.add_patch(arrow)
    if label:
        mid_x, mid_y = (x1 + x2) / 2, (y1 + y2) / 2
        offset = 0.2 if labelpos == 'right' else -0.2
        ax.text(mid_x + offset, mid_y, label, ha='center', va='center',
                fontsize=10, bbox=dict(boxstyle='round', facecolor='white', alpha=0.9, linewidth=1.5))

# ============================================================================
# QNetwork (Simple)
# ============================================================================
def create_qnetwork_diagram():
    fig, ax = plt.subplots(1, 1, figsize=(10, 12))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 14)
    ax.axis('off')
    
    y = 13
    # Input
    create_box(ax, 5, y, 3, 0.8, 'Input States\n[B, L]', color='#FF6B6B', fontsize=13, bold=True)
    ax.text(8.5, y, 'B: batch size\nL: seq length', fontsize=9, va='center')
    
    y -= 1.5
    create_arrow(ax, 5, y+0.9, 5, y+0.3)
    
    # Embedding layer
    create_box(ax, 5, y, 3.5, 1.2, 'Embedding Layer\nnn.Embedding(2^n+1, embed_dim)\npadding_idx=2^n', 
               color='#4ECDC4', fontsize=11)
    ax.text(8.7, y, 'Tokens:\n0...2^n-1\n+ pad token', fontsize=9, va='center')
    
    y -= 1.8
    create_arrow(ax, 5, y+0.9, 5, y+0.3, label='[B, L, D]')
    
    # Masking
    create_box(ax, 5, y, 3.5, 1.2, 'Apply Padding Mask\nmask = (pos < lengths)\nmasked_emb = emb * mask', 
               color='#FFE66D', fontsize=11)
    ax.text(1.2, y, 'Zero out\npadded\npositions', fontsize=9, va='center')
    
    y -= 1.8
    create_arrow(ax, 5, y+0.9, 5, y+0.3)
    
    # Mean pooling
    create_box(ax, 5, y, 3.5, 1.2, 'Mean Pooling\npooled = sum(masked_emb, dim=1)\n          / lengths', 
               color='#95E1D3', fontsize=11, bold=True)
    ax.text(8.7, y, 'Aggregate\nsequence\ninfo', fontsize=9, va='center')
    
    y -= 1.8
    create_arrow(ax, 5, y+0.9, 5, y+0.3, label='[B, D]')
    
    # Linear projection
    create_box(ax, 5, y, 3.5, 1.0, 'Linear Projection\nnn.Linear(embed_dim, action_space)', 
               color='#C7CEEA', fontsize=11)
    
    y -= 1.5
    create_arrow(ax, 5, y+0.8, 5, y+0.3)
    
    # Output
    create_box(ax, 5, y, 3, 0.8, 'Q-Values\n[B, action_space]', color='#FF6B6B', fontsize=13, bold=True)
    
    # Summary box
    ax.text(5, 0.8, 'Pros: Simple, fast, few parameters\nCons: Limited expressiveness, no sequence modeling', 
            ha='center', fontsize=11, style='italic',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9, linewidth=2))
    
    plt.title('QNetwork Architecture\nSimple Mean Pooling Approach', 
              fontsize=18, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('/workspace/adua/sortingnets/outputs/qnetwork_simple.png', dpi=200, bbox_inches='tight')
    print("✅ QNetwork diagram saved")

# ============================================================================
# AttentionQNetwork
# ============================================================================
def create_attention_qnetwork_diagram():
    fig, ax = plt.subplots(1, 1, figsize=(12, 14))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 16)
    ax.axis('off')
    
    y = 15
    # Input
    create_box(ax, 6, y, 3, 0.8, 'Input States\n[B, L]', color='#FF6B6B', fontsize=13, bold=True)
    
    y -= 1.5
    create_arrow(ax, 6, y+0.9, 6, y+0.3)
    
    # Embedding layer
    create_box(ax, 6, y, 3.5, 1.2, 'Embedding Layer\nnn.Embedding(2^n+1, embed_dim)', 
               color='#4ECDC4', fontsize=11)
    
    y -= 1.8
    create_arrow(ax, 6, y+0.9, 6, y+0.3, label='[B, L, D]')
    
    # Split into 3 branches
    create_box(ax, 6, y, 2, 0.6, 'Split for Q, K, V', color='#F8F8F8', fontsize=10)
    
    y -= 1.2
    create_arrow(ax, 6, y+0.4, 3, y-0.5)
    create_arrow(ax, 6, y+0.4, 6, y-0.5)
    create_arrow(ax, 6, y+0.4, 9, y-0.5)
    
    y -= 1.2
    
    # Q (learnable parameter)
    create_box(ax, 3, y, 2.2, 1.0, 'Learnable Query\nnn.Parameter(D)\n→ [B, 1, D]', 
               color='#FFD93D', fontsize=10, bold=True)
    ax.text(1, y, 'Fixed\nlearned\nquery', fontsize=9, va='center')
    
    # K projection
    create_box(ax, 6, y, 2.2, 1.0, 'Key Projection\nK = nn.Linear(D, D)\nK(emb)', 
               color='#6BCB77', fontsize=10)
    
    # V projection
    create_box(ax, 9, y, 2.2, 1.0, 'Value Projection\nV = nn.Linear(D, D)\nV(emb)', 
               color='#4D96FF', fontsize=10)
    
    y -= 1.5
    create_arrow(ax, 3, y+0.3, 5, y-0.5)
    create_arrow(ax, 6, y+0.3, 6, y-0.5)
    create_arrow(ax, 9, y+0.3, 7, y-0.5)
    
    y -= 1.2
    
    # Multi-head attention
    create_box(ax, 6, y, 4.5, 1.4, 'Multi-Head Attention\nnn.MultiheadAttention(embed_dim, num_heads)\nQ × K^T / √d, softmax, × V', 
               color='#95E1D3', fontsize=11, bold=True)
    ax.text(10.5, y, 'Attention\nweights\nover\nsequence', fontsize=9, va='center')
    
    y -= 2
    create_arrow(ax, 6, y+0.8, 6, y+0.3, label='[B, 1, D]')
    
    # Squeeze
    create_box(ax, 6, y, 2.5, 0.7, 'Squeeze dim 1\n[B, 1, D] → [B, D]', color='#FFE66D', fontsize=10)
    
    y -= 1.2
    create_arrow(ax, 6, y+0.5, 6, y+0.3)
    
    # Linear projection
    create_box(ax, 6, y, 3.5, 1.0, 'Linear Projection\nnn.Linear(embed_dim, action_space)', 
               color='#C7CEEA', fontsize=11)
    
    y -= 1.5
    create_arrow(ax, 6, y+0.8, 6, y+0.3)
    
    # Output
    create_box(ax, 6, y, 3, 0.8, 'Q-Values\n[B, action_space]', color='#FF6B6B', fontsize=13, bold=True)
    
    # Summary box
    ax.text(6, 0.8, 'Pros: Learnable attention, weighted pooling\nCons: Single attention step, more parameters than simple', 
            ha='center', fontsize=11, style='italic',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9, linewidth=2))
    
    plt.title('AttentionQNetwork Architecture\nSingle Learnable Query with Multi-Head Attention', 
              fontsize=18, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('/workspace/adua/sortingnets/outputs/attention_qnetwork.png', dpi=200, bbox_inches='tight')
    print("✅ AttentionQNetwork diagram saved")

# ============================================================================
# MLPQNetwork
# ============================================================================
def create_mlp_qnetwork_diagram():
    fig, ax = plt.subplots(1, 1, figsize=(10, 14))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 16)
    ax.axis('off')
    
    y = 15
    # Input
    create_box(ax, 5, y, 3, 0.8, 'Input States\n[B, L]', color='#FF6B6B', fontsize=13, bold=True)
    
    y -= 1.5
    create_arrow(ax, 5, y+0.9, 5, y+0.3)
    
    # Embedding layer
    create_box(ax, 5, y, 3.5, 1.2, 'Embedding Layer\nnn.Embedding(2^n+1, embed_dim)', 
               color='#4ECDC4', fontsize=11)
    
    y -= 1.8
    create_arrow(ax, 5, y+0.9, 5, y+0.3, label='[B, L, D]')
    
    # Masking & Mean pooling
    create_box(ax, 5, y, 3.5, 1.2, 'Masked Mean Pooling\nmask & sum / lengths', 
               color='#95E1D3', fontsize=11, bold=True)
    
    y -= 1.8
    create_arrow(ax, 5, y+0.9, 5, y+0.3, label='[B, D]')
    
    # MLP stack
    create_box(ax, 5, y, 3.5, 0.9, 'MLP Layer 1\nLinear(D, hidden[0]) + ReLU', 
               color='#FFB4B4', fontsize=11)
    ax.text(8.5, y, 'Deep\nfeature\nextraction', fontsize=9, va='center')
    
    y -= 1.3
    create_arrow(ax, 5, y+0.7, 5, y+0.3)
    
    create_box(ax, 5, y, 3.5, 0.9, 'MLP Layer 2\nLinear(hidden[0], hidden[1]) + ReLU', 
               color='#FFB4B4', fontsize=11)
    
    y -= 1.3
    create_arrow(ax, 5, y+0.7, 5, y+0.3)
    
    ax.text(1.5, y, '...', fontsize=24, style='italic', color='gray', weight='bold')
    
    create_box(ax, 5, y, 3.5, 0.9, 'MLP Layer N\nLinear(hidden[N-2], hidden[N-1]) + ReLU', 
               color='#FFB4B4', fontsize=11)
    
    y -= 1.3
    create_arrow(ax, 5, y+0.7, 5, y+0.3, label='[B, hidden[-1]]')
    
    # Final linear
    create_box(ax, 5, y, 3.5, 1.0, 'Output Linear\nnn.Linear(hidden[-1], action_space)', 
               color='#C7CEEA', fontsize=11)
    
    y -= 1.5
    create_arrow(ax, 5, y+0.8, 5, y+0.3)
    
    # Output
    create_box(ax, 5, y, 3, 0.8, 'Q-Values\n[B, action_space]', color='#FF6B6B', fontsize=13, bold=True)
    
    # Summary box
    ax.text(5, 1.0, 'Pros: Deep feature learning, configurable depth\nCons: More parameters, risk of overfitting', 
            ha='center', fontsize=11, style='italic',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9, linewidth=2))
    
    # Config note
    ax.text(5, 0.2, 'Config: mlp_layers=N, hidden_dims=[h₁, h₂, ..., hₙ]', 
            ha='center', fontsize=10, style='italic', color='darkblue')
    
    plt.title('MLPQNetwork Architecture\nMean Pooling + Deep MLP Stack', 
              fontsize=18, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('/workspace/adua/sortingnets/outputs/mlp_qnetwork.png', dpi=200, bbox_inches='tight')
    print("✅ MLPQNetwork diagram saved")

# ============================================================================
# TransformerQNetwork
# ============================================================================
def create_transformer_qnetwork_diagram():
    fig, ax = plt.subplots(1, 1, figsize=(11, 15))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 17)
    ax.axis('off')
    
    y = 16
    # Input
    create_box(ax, 5.5, y, 3, 0.8, 'Input States\n[B, L]', color='#FF6B6B', fontsize=13, bold=True)
    
    y -= 1.5
    create_arrow(ax, 5.5, y+0.9, 5.5, y+0.3)
    
    # Embedding layer
    create_box(ax, 5.5, y, 3.5, 1.2, 'Embedding Layer\nnn.Embedding(2^n+1, embed_dim)', 
               color='#4ECDC4', fontsize=11)
    
    y -= 1.8
    create_arrow(ax, 5.5, y+0.9, 5.5, y+0.3, label='[B, L, D]')
    
    # Transformer Encoder Layer 1
    create_box(ax, 5.5, y, 4.5, 1.3, 'TransformerEncoderLayer 1\n• Multi-Head Self-Attention\n• LayerNorm + Residual\n• FFN + LayerNorm + Residual', 
               color='#95E1D3', fontsize=10, bold=True)
    ax.text(9.8, y, 'Full\nself-\nattention\nover\nsequence', fontsize=9, va='center')
    
    y -= 1.8
    create_arrow(ax, 5.5, y+0.8, 5.5, y+0.3)
    
    # Transformer Encoder Layer 2
    create_box(ax, 5.5, y, 4.5, 1.3, 'TransformerEncoderLayer 2\n• Multi-Head Self-Attention\n• LayerNorm + Residual\n• FFN + LayerNorm + Residual', 
               color='#95E1D3', fontsize=10, bold=True)
    
    y -= 1.8
    create_arrow(ax, 5.5, y+0.8, 5.5, y+0.3)
    
    ax.text(1.2, y, '...', fontsize=24, style='italic', color='gray', weight='bold')
    ax.text(1.2, y-0.5, f'×{4}', fontsize=16, style='italic', color='gray')
    
    # Transformer Encoder Layer N
    create_box(ax, 5.5, y, 4.5, 1.3, 'TransformerEncoderLayer N\n• Multi-Head Self-Attention\n• LayerNorm + Residual\n• FFN + LayerNorm + Residual', 
               color='#95E1D3', fontsize=10, bold=True)
    
    y -= 1.8
    create_arrow(ax, 5.5, y+0.8, 5.5, y+0.3, label='[B, L, D]')
    
    # Mean pooling
    create_box(ax, 5.5, y, 3.5, 1.0, 'Masked Mean Pooling\nsum(masked, dim=1) / lengths', 
               color='#FFE66D', fontsize=11, bold=True)
    
    y -= 1.5
    create_arrow(ax, 5.5, y+0.8, 5.5, y+0.3, label='[B, D]')
    
    # Linear projection
    create_box(ax, 5.5, y, 3.5, 1.0, 'Linear Projection\nnn.Linear(embed_dim, action_space)', 
               color='#C7CEEA', fontsize=11)
    
    y -= 1.5
    create_arrow(ax, 5.5, y+0.8, 5.5, y+0.3)
    
    # Output
    create_box(ax, 5.5, y, 3, 0.8, 'Q-Values\n[B, action_space]', color='#FF6B6B', fontsize=13, bold=True)
    
    # Summary box
    ax.text(5.5, 0.8, 'Pros: Full sequence modeling, state-of-the-art architecture\nCons: Most parameters, slowest, needs more data', 
            ha='center', fontsize=11, style='italic',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.9, linewidth=2))
    
    # Config note
    ax.text(5.5, 0.1, 'Config: num_layers=4, num_heads=4, d_model=embed_dim', 
            ha='center', fontsize=10, style='italic', color='darkblue')
    
    plt.title('TransformerQNetwork Architecture\nFull Transformer Encoder Stack', 
              fontsize=18, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig('/workspace/adua/sortingnets/outputs/transformer_qnetwork.png', dpi=200, bbox_inches='tight')
    print("✅ TransformerQNetwork diagram saved")

# Create all diagrams
if __name__ == "__main__":
    create_qnetwork_diagram()
    create_attention_qnetwork_diagram()
    create_mlp_qnetwork_diagram()
    create_transformer_qnetwork_diagram()
    print("\n✅ All individual architecture diagrams created successfully!")




