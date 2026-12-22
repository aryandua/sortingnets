# Standardized Graphs Index

All graphs in this folder use consistent styling for publication-quality visualizations.

**Generated:** November 30, 2025  
**Total graphs:** 24  
**Total size:** 5.0 MB

## Training Analysis

### Training Signals
1. **TrainingSignals.png** (575 KB)
   - 4-panel detailed view showing training dynamics
   - Panels: Average Reward, Q-Value Estimates, Average Steps, Best Solution
   - Data from n=10, 11, 12, 13, 14

2. **TrainingSignalsSimple.png** (291 KB)
   - 2-panel simplified version for research papers
   - Left: Average Return Improvement Over Training
   - Right: Q-Value Estimates Over Training
   - Data from n=10, 11, 12, 13, 14

## Throughput Analysis

3. **throughput_steps_per_second.png** (171 KB)
   - Steps per second vs network size (n=7 to 14)
   - Shows training speed degradation as n increases

4. **throughput_episodes_per_second.png** (166 KB)
   - Episodes per second vs network size (n=7 to 14)
   - Demonstrates throughput scaling

5. **throughput_combined.png** (281 KB)
   - Combined 2-panel view of steps/sec and episodes/sec
   - Comprehensive throughput comparison

6. **throughput_timeseries.png** (685 KB)
   - 8-panel grid showing steps/sec over training for each n
   - Demonstrates stability of throughput during training

## Time Distribution Analysis

### Pie Charts
7. **time_distribution_pie_charts.png** (383 KB)
   - 3-panel pie chart comparison for n=12, 13, 14
   - Shows breakdown of Q-learning, environment, and other operations

8. **qlearning_components_breakdown.png** (342 KB)
   - 3-panel view showing Q-learning operation breakdown
   - Relative proportions within Q-learning components

9. **time_breakdown_pie_n14.png** (290 KB)
   - Detailed pie chart for n=14
   - Shows theoretical vs actual time breakdown

### Stacked/Bar Charts
10. **time_distribution_stacked.png** (124 KB)
    - Stacked bar chart of time distribution
    - Comparison across different n values

11. **time_distribution_grouped.png** (105 KB)
    - Grouped bar chart view of time components
    - Easier comparison of individual operations

12. **time_distribution_detailed.png** (139 KB)
    - Detailed breakdown of all timing operations
    - Granular view of time allocation

### Time Series
13. **time_distribution_timeseries.png** (204 KB)
    - Time distribution evolution over episodes
    - Shows how time allocation changes during training

## Computational Overhead Analysis

14. **theoretical_vs_actual_time.png** (146 KB)
    - Comparison of theoretical compute time vs actual measured time
    - Shows overhead factors for n=12, 13, 14

15. **time_breakdown_stacked.png** (195 KB)
    - Stacked bar showing where Q-update time is spent
    - Categories: Theoretical Compute, Replay/Memory, PyTorch Overhead, GPU Inefficiency, Other

16. **computational_efficiency.png** (172 KB)
    - GPU/PyTorch computational efficiency as percentage
    - Higher is better, shows overhead percentage

17. **q_updates_per_step.png** (98 KB)
    - Number of Q-updates performed per environment step
    - Consistency check for learning frequency

18. **time_per_q_update.png** (99 KB)
    - Time per Q-update across different values of n
    - Shows scaling of update time

19. **accounted_vs_unaccounted_time.png** (97 KB)
    - Comparison of measured vs total time
    - Helps identify timing accounting gaps

## Benchmark Analysis

20. **first_3_steps_simple.png** (134 KB)
    - Transition time for first 3 steps vs n (n=4 to 14)
    - Shows step 1, step 2, step 3, and mean times
    - Identifies performance cliff at n≥12

21. **state_size_evolution.png** (202 KB)
    - 6-panel grid showing state tensor size evolution
    - One panel each for n=4, 6, 8, 10, 12, 14
    - Demonstrates how state space grows during execution

## Search Space Analysis

22. **difficulty_plot.png** (65 KB)
    - Sorting network search space size vs n
    - Contextualized with RL benchmarks (CartPole, Atari, Rubik's Cube, Chess)
    - Log scale visualization showing exponential growth

## Evaluation Results

23. **network_sizes_histogram.png** (61 KB)
    - Histogram of network sizes from n=14 evaluation (solved only)
    - Source: eval_results/n14_ep70000_fixed2/raw_results.jsonl
    - 8,271 solved trials (99.88% success rate)
    - Network sizes range from 51 to 61 comparators (mean: 53.49)

24. **network_sizes_histogram_all.png** (65 KB)
    - Histogram of network sizes from n=14 evaluation (all trials)
    - Includes both solved (8,271) and unsolved (10) trials
    - Total: 8,281 trials

## Usage in Papers

### Recommended for Main Text:
- TrainingSignalsSimple.png
- throughput_combined.png
- difficulty_plot.png
- theoretical_vs_actual_time.png
- network_sizes_histogram.png

### Recommended for Appendix:
- TrainingSignals.png (detailed 4-panel)
- throughput_timeseries.png
- time_distribution_pie_charts.png
- All computational overhead analysis graphs

### For Technical Reports:
- All graphs provide comprehensive coverage of the system

## Styling Details

All graphs use:
- **Style:** seaborn-v0_8-paper
- **Color palette:** ['#2E86AB', '#A23B72', '#F18F01', '#C73E1D', '#6A4C93', '#1B9AAA', '#DD6E42']
- **Font sizes:** Base 12pt, Labels 14pt, Titles 14pt
- **Grid:** Alpha 0.3
- **Line width:** 1.5-2.0
- **Marker size:** 8
- **DPI:** 300 (high resolution)

## Regeneration

To regenerate all graphs, run:

```bash
cd /workspace/adua/sortingnets
source .venv/bin/activate

# Individual scripts
python difficulty_plot.py
python plot_first_3_steps_simple.py
python analyze_state_size.py
python scripts/analyze_throughput.py
python scripts/create_qlearning_pie_charts.py
python scripts/visualize_overhead_breakdown.py
python scripts/generate_report_graphs.py

# Histogram (requires evaluation results)
python scripts/plot_histogram.py \
  --input eval_results/n14_ep70000_fixed2/raw_results.jsonl \
  --output standardized_graphs/network_sizes_histogram.png \
  --solved_only

python scripts/plot_histogram.py \
  --input eval_results/n14_ep70000_fixed2/raw_results.jsonl \
  --output standardized_graphs/network_sizes_histogram_all.png
```

All outputs will be saved to their respective directories and copied to `standardized_graphs/`.

