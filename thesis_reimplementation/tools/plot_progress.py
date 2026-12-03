from collections import defaultdict
from pathlib import Path
from statistics import mean
import json

import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator

root = Path(__file__).resolve().parents[1] / 'results'
target = {7: 16, 8: 19, 9: 25, 10: 29, 11: 35, 12: 39, 13: 45, 14: 51}
colors = ['#006D77', '#3558A7', '#A1490F', '#7A4687']
styles = ['-', '--', '-.', ':']
runs = {width: root / (f'gpu/train-n{width}' if width >= 12 else f'cpu-runs/n{width}')
        for width in target}
summaries = {width: json.loads((run / 'summary.json').read_text())
             for width, run in runs.items()}
x_max = 1.27 * max(row['steps'] for row in summaries.values())
fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), layout='constrained', sharey=True)
for ax, widths in zip(axes, (range(7, 11), range(11, 15))):
    for width, color, style in zip(widths, colors, styles):
        run = runs[width]
        summary = summaries[width]
        rows = [json.loads(line) for line in (run / 'improvements.jsonl').read_text().splitlines()]
        rows = [row for row in rows if row['steps'] <= summary['steps']]
        x = [row['steps'] for row in rows] + [summary['steps']]
        y = [row['comparator_count'] / target[width] for row in rows] + [rows[-1]['comparator_count'] / target[width]]
        ax.step(x, y, where='post', lw=2, color=color, linestyle=style, label=f'{width} inputs')
        ax.scatter(x[-1], y[-1], color=color, s=20, zorder=3)
    ax.axhline(1, color='#535B63', lw=1, alpha=.85)
    ax.set(xscale='log', xlim=(50, x_max), ylim=(.85, 7.05), xlabel='Environment transitions')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f'{v / 1e6:g}M' if v >= 1e6 else f'{v / 1e3:g}k' if v >= 1e3 else f'{v:g}'))
    ax.yaxis.set_major_locator(MultipleLocator(1))
    ax.grid(axis='y', linewidth=.7, color='#DDE2E8')
    ax.spines[['top', 'right']].set_visible(False)
    ax.legend(loc='upper right', frameon=False, ncol=2, fontsize=9)
axes[0].set_ylabel('Best verified count ÷ thesis target')
fig.suptitle('Verified comparator counts during training', fontsize=15, x=.1, ha='left')
fig.savefig(root / 'training-progress.png', dpi=200, facecolor='white')
plt.close(fig)

fig, axes = plt.subplots(2, 2, figsize=(10, 6.5), layout='constrained', sharex=True)
signals = list(zip((ax for ax in axes.flat), (
    ('return', 'Mean episode return'),
    ('mean_selected_q', 'Mean selected-action Q-value'),
    ('episode_steps', 'Mean episode length'),
    ('comparator_count', 'Best verified comparator count'),
)))
for width, color in zip(range(10, 15), [*colors, '#516821']):
    run = runs[width]
    summary = summaries[width]
    logged = [json.loads(line) for line in (run / 'training.jsonl').read_text().splitlines()]
    logged = {row['episode']: row for row in logged if row['steps'] <= summary['steps']}
    bins = defaultdict(list)
    for episode, row in sorted(logged.items()):
        bins[(episode - 1) // 500].append(row)
    for ax, (key, _) in signals[:3]:
        points = [(mean(row['episode'] for row in group if row[key] is not None),
                   mean(row[key] for row in group if row[key] is not None))
                  for group in bins.values() if any(row[key] is not None for row in group)]
        ax.plot(*zip(*points), color=color, lw=1.65)
    improvements = [json.loads(line) for line in
                    (run / 'improvements.jsonl').read_text().splitlines()]
    improvements = [row for row in improvements if row['steps'] <= summary['steps']]
    x = [row['episode'] for row in improvements] + [summary['episodes']]
    best = [row['comparator_count'] for row in improvements]
    axes[1, 1].step(x, [*best, best[-1]], where='post', lw=1.75, color=color,
                   label=f'{width} inputs')
axes[1, 1].set_yscale('log')
axes[1, 1].yaxis.set_major_locator(FixedLocator([30, 50, 100, 200, 400]))
axes[1, 1].yaxis.set_major_formatter(FuncFormatter(lambda val, _: f'{val:g}'))
axes[1, 1].legend(loc='upper right', ncol=2, fontsize=8)
for ax, (_, title) in signals:
    ax.set_title(title, loc='left', fontsize=11)
    ax.set_xlim(left=0)
    ax.grid(axis='y', linewidth=.7, color='#DDE2E8')
    ax.spines[['top', 'right']].set_visible(False)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda val, _: f'{val / 1e3:g}k' if val else '0'))
for ax in axes[1]:
    ax.set_xlabel('Training episode')
fig.suptitle('Training signals for widths 10–14', fontsize=15, x=.05, ha='left')
fig.savefig(root / 'training-signals.png', dpi=200, facecolor='white')
plt.close(fig)

fixed_prefix = root / 'transfer' / '70000-fixed-prefix'
if (fixed_prefix / 'complete').exists():
    summary = json.loads((fixed_prefix / 'summary.json').read_text())
    counts = {int(size): count for size, count in summary['successes_by_comparator_count'].items()}
    if counts:
        sizes = sorted(counts)
        fig, ax = plt.subplots(figsize=(7, 3.6), layout='constrained')
        ax.bar(sizes, [counts[size] for size in sizes], width=.77,
               color=['#A1490F' if size == 51 else '#006D77' for size in sizes])
        ax.set(title='Verified fixed-prefix completions at episode 70,000',
               xlabel='Comparators', ylabel='Completed prefixes', xticks=sizes)
        ax.grid(axis='y', linewidth=.7, color='#DDE2E8')
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
        fig.savefig(root / 'fixed-prefix-completions.png', dpi=200, facecolor='white')
