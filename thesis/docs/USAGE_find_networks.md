# Using find_networks_n14_model.py

This script uses the trained n=14 checkpoint (ep70000) to find sorting networks for smaller problem sizes (n=4 to n=13).

## Basic Usage

```bash
# Find networks for n=7 with epsilon-greedy (epsilon=0.05)
python3 find_networks_n14_model.py \
    --checkpoint n14_chkpts_51run/checkpoint_ep70000.pt \
    --n 7 \
    --epsilon 0.05 \
    --num_episodes 20 \
    --output networks_n7.json

# Find networks using pure greedy policy (epsilon=0.0)
python3 find_networks_n14_model.py \
    --checkpoint n14_chkpts_51run/checkpoint_ep70000.pt \
    --n 10 \
    --epsilon 0.0 \
    --num_episodes 20 \
    --output networks_n10_greedy.json
```

## Batch Processing for All n=4..13

```bash
# Using greedy policy
for n in {4..13}; do
    python3 find_networks_n14_model.py \
        --checkpoint n14_chkpts_51run/checkpoint_ep70000.pt \
        --n $n \
        --epsilon 0.0 \
        --num_episodes 20 \
        --output results/networks_n${n}_greedy.json
done

# Using epsilon-greedy (epsilon=0.05)
for n in {4..13}; do
    python3 find_networks_n14_model.py \
        --checkpoint n14_chkpts_51run/checkpoint_ep70000.pt \
        --n $n \
        --epsilon 0.05 \
        --num_episodes 20 \
        --output results/networks_n${n}_eps005.json
done
```

## Using a Different Checkpoint

```bash
# Use the 50k checkpoint instead of 70k
python3 find_networks_n14_model.py \
    --checkpoint n14_chkpts_51run/checkpoint_ep50000.pt \
    --n 6 \
    --epsilon 0.0 \
    --num_episodes 20 \
    --output networks_n6_ep50k.json
```

## Command-Line Options

- `--checkpoint`: Path to the checkpoint file (required)
- `--n`: Problem size (number of wires), must be < 14 (required)
- `--num_episodes`: Number of episodes to run (default: 20)
- `--max_steps`: Maximum comparators per episode (default: 100)
- `--epsilon`: Epsilon for epsilon-greedy exploration (default: 0.0 = pure greedy)
- `--device`: Device to use (cuda/cpu, default: cuda)
- `--output`: Output JSON file path (default: networks_n{n}.json)
- `--verbose`: Print step-by-step information

## Output Format

The script outputs a JSON file with the following structure:

```json
{
  "n": 7,
  "n_model": 14,
  "checkpoint": "n14_chkpts_51run/checkpoint_ep70000.pt",
  "epsilon": 0.05,
  "num_episodes": 5,
  "max_steps": 100,
  "known_optimal": 16,
  "episodes": [
    {
      "episode": 1,
      "num_comparators": 19,
      "success": true,
      "reward": 1.0,
      "actions": [[4,6], [0,4], [4,6], ...]
    },
    ...
  ],
  "summary": {
    "success_rate": 1.0,
    "successes": 5,
    "unique_networks": 3,
    "best": 18,
    "worst": 19,
    "mean": 18.4,
    "std": 0.49,
    "gap_from_optimal": 2
  }
}
```

## Recommended Epsilon Values

Based on our experiments:

| n | Recommended ε | Success Rate | Best Gap from Optimal |
|---|--------------|--------------|----------------------|
| 4 | 0.20 | 100% | 0 (optimal) |
| 5 | 0.05 | 100% | 0 (optimal) |
| 6 | 0.10-0.50 | 50-100% | +1 |
| 7 | 0.05 | 100% | 0 (optimal) |
| 8 | 0.10 | 100% | +3 |
| 9 | 0.05 | 100% | +2 |
| 10 | 0.10-0.40 | 10-45% | +5 |
| 11 | 0.05 | 100% | +5 |
| 12 | 0.05 | 100% | +5 |
| 13 | 0.05 | 100% | +2 |

**Note**: For n=6 and n=10, the 70k checkpoint struggles even with exploration. The 50k checkpoint performs much better on these sizes with greedy policy.

