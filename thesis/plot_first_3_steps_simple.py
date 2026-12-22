#!/usr/bin/env python3
"""Simple plot of first 3 steps timing."""

import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / 'scripts'))
from plot_style import setup_plot_style, COLORS

# Apply consistent styling
setup_plot_style()

# Data from the benchmark
n_values = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
step1_times = [0.0624, 0.0687, 0.0654, 0.0617, 0.0644, 0.0628, 0.0629, 0.0659, 0.1037, 0.1168, 0.1247]
step2_times = [0.0720, 0.0675, 0.0709, 0.0693, 0.0709, 0.0737, 0.0713, 0.0738, 0.1102, 0.1197, 0.1242]
step3_times = [0.0704, 0.0665, 0.0681, 0.0681, 0.0684, 0.0682, 0.0705, 0.0681, 0.0877, 0.1135, 0.1215]
mean_times = [0.0683, 0.0676, 0.0681, 0.0663, 0.0679, 0.0683, 0.0682, 0.0693, 0.1006, 0.1167, 0.1235]

# Create the plot
fig, ax = plt.subplots(1, 1, figsize=(10, 7))

ax.plot(n_values, step1_times, 'o-', linewidth=2, markersize=8, label='Step 1', alpha=0.8, color=COLORS[0])
ax.plot(n_values, step2_times, 'o-', linewidth=2, markersize=8, label='Step 2', alpha=0.8, color=COLORS[1])
ax.plot(n_values, step3_times, 'o-', linewidth=2, markersize=8, label='Step 3', alpha=0.8, color=COLORS[2])
ax.plot(n_values, mean_times, '-', linewidth=2.5, markersize=10, marker='s', label='Mean', alpha=0.9, color=COLORS[3])

ax.set_xlabel('n (number of elements)')
ax.set_ylabel('Time per transition (ms)')
ax.set_title('First 3 Steps: Transition Time vs n')
ax.grid(True, alpha=0.3)
ax.legend(loc='upper left')

# Set x-axis to show all n values
ax.set_xticks(n_values)

plt.tight_layout()
plt.savefig('/workspace/adua/sortingnets/outputs/first_3_steps_simple.png', dpi=150, bbox_inches='tight')
print("✅ Graph saved to /workspace/adua/sortingnets/outputs/first_3_steps_simple.png")

plt.show()




