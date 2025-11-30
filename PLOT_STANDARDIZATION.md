# Plot Standardization Summary

All graphs in the sorting networks project have been standardized to use consistent styling for publication-quality visualizations.

## Common Style Module

**File:** `scripts/plot_style.py`

This module provides:
- Standard matplotlib style configuration (`seaborn-v0_8-paper`)
- Consistent font sizes across all elements
- Standard color palette: `['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A4C93', '#1B9AAA', '#DD6E42']`

## Standardized Scripts

The following scripts have been updated to use the common styling:

### 1. **scripts/analyze_throughput.py**
- Generates: Training throughput graphs (steps/sec, episodes/sec vs network size)
- Outputs: `throughput_analysis/throughput_*.png`

### 2. **plot_first_3_steps_simple.py**
- Generates: "First 3 Steps: Transition Time vs n"
- Outputs: `outputs/first_3_steps_simple.png`

### 3. **analyze_state_size.py**
- Generates: "n=4 state size evolution, n=5 state size evolution..." (6-panel grid)
- Outputs: `outputs/state_size_evolution.png`

### 4. **difficulty_plot.py**
- Generates: "Sorting-Network Search Space Contextualized"
- Outputs: `difficulty_plot.png`

### 5. **scripts/plot_histogram.py**
- Generates: "Histogram of Network Sizes (num_actions)"
- Usage: `--solved_only` flag for solved trials only

### 6. **scripts/create_qlearning_pie_charts.py**
- Generates: "Time Distribution: Q-learning vs environment operations"
- Outputs: `qlearning_time_analysis/time_distribution_pie_charts.png`
- Also creates: Q-learning component breakdown

### 7. **scripts/visualize_overhead_breakdown.py**
- Generates: Multiple overhead analysis visualizations
- Outputs: `computation_overhead_analysis/theoretical_vs_actual_time.png` and others

### 8. **scripts/generate_report_graphs.py**
- Generates: Training signals graphs for research report
- Outputs: `TrainingSignals.png`, `TrainingSignalsSimple.png`

## Style Specifications

### Colors
- Primary: `#2E86AB` (blue)
- Secondary: `#A23B72` (pink/purple)
- Tertiary: `#F18F01` (orange)
- Quaternary: `#C73E1D` (red)
- Additional: `#6A4C93`, `#1B9AAA`, `#DD6E42`

### Typography
- Base font size: 12pt
- Axis labels: 14pt
- Axis titles: 14pt
- Tick labels: 12pt
- Legend: 11pt
- Figure title: 16pt

### Visual Elements
- Grid alpha: 0.3
- Line width: 1.5-2.0 (context dependent)
- Marker size: 8
- No bold font weights (consistent with paper style)

## Usage

All scripts now automatically apply the standardized style when imported:

```python
from plot_style import setup_plot_style, COLORS

# Apply consistent styling
setup_plot_style()

# Use standard colors
plt.plot(x, y, color=COLORS[0])  # Use first color from palette
```

## Benefits

1. **Consistency**: All graphs have uniform appearance
2. **Publication-ready**: Professional styling suitable for papers
3. **Maintainability**: Single source of truth for styling
4. **Accessibility**: Carefully chosen color palette with good contrast
5. **Scalability**: Easy to update all graphs by modifying one file

## Testing

To verify the standardization:
1. Run any of the updated scripts
2. Check that graphs use the standard color palette
3. Verify font sizes match specifications
4. Ensure grid alpha is 0.3
5. Confirm no bold font weights are present

