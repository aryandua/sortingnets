# Playing with the Trained Sorting Network Model

This guide shows you how to interact with your trained MLPQNetwork model for sorting networks.

## Files

- **`play_with_model.py`** - Main interactive script with full functionality
- **`demo_model.py`** - Simple demo that runs automatically without interaction

## Quick Start

### 1. Run the Demo

```bash
# Activate your virtual environment
source .venv/bin/activate

# Run the demo with default checkpoint
python3 demo_model.py

# Or specify a different checkpoint
python3 demo_model.py checkpoints/checkpoint_ep100000.pt
```

### 2. Interactive Mode

For more control, use the interactive mode:

```bash
source .venv/bin/activate
python3 play_with_model.py checkpoints/checkpoint_ep51000.pt
```

#### Interactive Commands

Once in interactive mode, you can use these commands:

- **`run [max_steps] [epsilon]`** - Run a single episode
  - Examples:
    - `run` - Run with default settings (100 steps, greedy)
    - `run 150` - Run for max 150 steps
    - `run 100 0.1` - Run with epsilon=0.1 (10% random actions)

- **`test [num_episodes]`** - Test multiple episodes and show statistics
  - Examples:
    - `test` - Test 10 episodes (default)
    - `test 50` - Test 50 episodes

- **`qvals`** - Show Q-values for all actions at the initial state
  - Displays top 20 actions ranked by Q-value

- **`best`** - Show the best solution found during training
  - Displays the full sequence of comparators

- **`quit`** or `exit` - Exit the program

### 3. Using as a Python Module

You can also import and use the ModelPlayer class in your own scripts:

```python
from play_with_model import ModelPlayer

# Load the model
player = ModelPlayer("checkpoints/checkpoint_ep51000.pt")

# Run a single episode
actions, reward, success = player.run_episode(
    max_steps=100,
    greedy=True,
    verbose=True
)

# Test multiple episodes
stats = player.test_multiple_episodes(
    num_episodes=20,
    max_steps=100,
    greedy=True
)

# Get Q-values for a specific state
q_values = player.get_q_values(state)

# Select the best action
best_action = player.select_greedy_action(state)

# Show the best solution from training
player.visualize_best_solution()

# Analyze Q-values
player.compare_q_values()
```

## Features

### ModelPlayer Class

The `ModelPlayer` class provides these main features:

1. **Load and inspect trained models**
   - Automatically infers model architecture from checkpoint
   - Shows training statistics (episode, epsilon, best found, etc.)
   - Displays model size and parameters

2. **Run episodes with the learned policy**
   - Greedy (always best action) or epsilon-greedy
   - Detailed step-by-step output
   - Track actions, rewards, and success

3. **Analyze model behavior**
   - View Q-values for all actions
   - See which comparators the model prefers
   - Compare different checkpoints

4. **Batch testing**
   - Run multiple episodes
   - Compute success rate and statistics
   - Find best/worst/average performance

## Example Output

### Best Solution from Training
```
Best Solution from Training (52 comparators)
======================================================================

  1. Compare-swap( 3, 13)
  2. Compare-swap( 1,  9)
  3. Compare-swap( 0, 12)
  ...
```

### Episode Run
```
Step 1: Action 45 -> Compare(3, 13)
  State size: 16384 -> 12288
  Q-value: -40.6037
  Reward: -1.0000, Total: -1.0000
...
✅ DONE! Sorting completed in 52 comparators
```

### Q-Values Analysis
```
Q-Values for Current State (state size: 16384)
======================================================================
Rank   Action   Comparator           Q-Value     
----------------------------------------------------------------------
1      45       ( 3, 13)             -40.603691
2      11       ( 0, 12)             -40.685123
3      21       ( 1,  9)             -40.726562
...
```

### Multiple Episodes Testing
```
✅ Episode 1: 52 comparators, reward=-50.00
✅ Episode 2: 53 comparators, reward=-51.00
...
Summary:
  Success rate: 100.0% (20/20)
  Successful episodes:
    Best: 52 comparators
    Worst: 55 comparators
    Average: 52.85 comparators
    Std: 0.93
```

## Tips

1. **Compare different checkpoints**: Load different checkpoints to see how the model improved over training
   ```bash
   python3 play_with_model.py checkpoints/checkpoint_ep10000.pt
   python3 play_with_model.py checkpoints/checkpoint_ep51000.pt
   ```

2. **Test with exploration**: Use epsilon > 0 to see how the model handles suboptimal actions
   ```
   >>> run 100 0.2  # 20% random actions
   ```

3. **Analyze Q-values**: Use `qvals` to understand which comparators the model considers most valuable

4. **Batch testing**: Use `test 100` to get reliable statistics over many episodes

## Troubleshooting

- **Import errors**: Make sure you're in the correct directory and have activated the virtual environment
  ```bash
  cd /workspace/adua/sortingnets
  source .venv/bin/activate
  ```

- **CUDA errors**: If you get CUDA errors, the script will automatically fall back to CPU

- **Checkpoint not found**: Specify the full path to your checkpoint file
  ```bash
  python3 play_with_model.py /full/path/to/checkpoint.pt
  ```

