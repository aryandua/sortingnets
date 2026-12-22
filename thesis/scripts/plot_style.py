"""
Common plotting style for all graphs in the sorting networks project.
Ensures consistent, publication-quality visualizations.
"""

import matplotlib.pyplot as plt

# Standard color palette
COLORS = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A4C93', '#1B9AAA', '#DD6E42']

def setup_plot_style():
    """Apply standard styling to matplotlib plots."""
    plt.style.use('seaborn-v0_8-paper')
    plt.rcParams['font.size'] = 12
    plt.rcParams['axes.labelsize'] = 14
    plt.rcParams['axes.titlesize'] = 14
    plt.rcParams['xtick.labelsize'] = 12
    plt.rcParams['ytick.labelsize'] = 12
    plt.rcParams['legend.fontsize'] = 11
    plt.rcParams['figure.titlesize'] = 16

def get_color(index):
    """Get a color from the standard palette by index."""
    return COLORS[index % len(COLORS)]

