# Plotting Scripts Reference

All plotting scripts in this project use standardized styling for consistency. See `PLOT_STANDARDIZATION.md` in the project root for details.

## Quick Start

To generate graphs with standardized styling, simply run the scripts as normal. The styling is applied automatically.

## Available Scripts

### Training Analysis

#### `generate_report_graphs.py`
Generates training signal graphs for the research report.
```bash
python scripts/generate_report_graphs.py
```
**Outputs:**
- `TrainingSignals.png` - 4-panel detailed view (reward, Q-values, steps, best network)
- `TrainingSignalsSimple.png` - 2-panel simplified version for papers

#### `analyze_throughput.py`
Analyzes training throughput across different network sizes.
```bash
python scripts/analyze_throughput.py
```
**Outputs:**
- `throughput_analysis/throughput_steps_per_second.png`
- `throughput_analysis/throughput_episodes_per_second.png`
- `throughput_analysis/throughput_combined.png`
- `throughput_analysis/throughput_timeseries.png`

### Performance Analysis

#### `create_qlearning_pie_charts.py`
Creates pie charts showing time distribution during training.
```bash
python scripts/create_qlearning_pie_charts.py
```
**Outputs:**
- `qlearning_time_analysis/time_distribution_pie_charts.png`
- `qlearning_time_analysis/qlearning_components_breakdown.png`

#### `visualize_overhead_breakdown.py`
Visualizes computational overhead breakdown.
```bash
python scripts/visualize_overhead_breakdown.py
```
**Outputs:**
- `computation_overhead_analysis/theoretical_vs_actual_time.png`
- `computation_overhead_analysis/time_breakdown_stacked.png`
- `computation_overhead_analysis/time_breakdown_pie_n14.png`
- `computation_overhead_analysis/computational_efficiency.png`

### Network Analysis

#### `plot_histogram.py`
Plots histogram of network sizes from evaluation results.
```bash
python scripts/plot_histogram.py --input raw_results.jsonl --output hist.png [--solved_only]
```

### Benchmarking

#### `plot_first_3_steps_simple.py` (root directory)
Plots transition time for first 3 steps across different n values.
```bash
python plot_first_3_steps_simple.py
```
**Output:** `outputs/first_3_steps_simple.png`

#### `analyze_state_size.py` (root directory)
Analyzes how state tensor size evolves during execution.
```bash
python analyze_state_size.py
```
**Output:** `outputs/state_size_evolution.png`

#### `difficulty_plot.py` (root directory)
Visualizes sorting network search space complexity.
```bash
python difficulty_plot.py
```
**Output:** `difficulty_plot.png`

## Customization

To customize the standardized style, edit `scripts/plot_style.py`:

```python
# scripts/plot_style.py

# Modify colors
COLORS = ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A4C93', '#1B9AAA', '#DD6E42']

# Modify font sizes
def setup_plot_style():
    plt.style.use('seaborn-v0_8-paper')
    plt.rcParams['font.size'] = 12  # Change base font size
    # ... etc
```

All scripts will automatically use the updated style.

## Color Palette

The standard color palette ensures consistency and good visual contrast:

| Index | Color Code | Description | Preview |
|-------|-----------|-------------|---------|
| 0 | `#2E86AB` | Blue (primary) | ████ |
| 1 | `#A23B72` | Pink/Purple | ████ |
| 2 | `#F18F01` | Orange | ████ |
| 3 | `#C73E1D` | Red | ████ |
| 4 | `#6A4C93` | Purple | ████ |
| 5 | `#1B9AAA` | Teal | ████ |
| 6 | `#DD6E42` | Burnt Orange | ████ |

## Adding New Plot Scripts

When creating new plotting scripts:

1. Import the style module:
```python
from plot_style import setup_plot_style, COLORS
setup_plot_style()
```

2. Use colors from the palette:
```python
plt.plot(x, y, color=COLORS[0])  # Use first color
plt.plot(x, z, color=COLORS[1])  # Use second color
```

3. Use standard grid settings:
```python
ax.grid(True, alpha=0.3)
```

4. Avoid bold font weights - the style uses regular weights for consistency.

## Troubleshooting

### Import Error
If you get an import error for `plot_style`, ensure your script includes:
```python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent / 'scripts'))  # For root scripts
# OR
sys.path.insert(0, str(Path(__file__).parent))  # For scripts already in scripts/
```

### Style Not Applied
Make sure `setup_plot_style()` is called before creating any plots.

### Colors Look Different
Ensure you're using `COLORS` from the module, not hardcoded color values.

