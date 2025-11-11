# N=14 Grid Sweep - Running

## Current Status

✅ **Grid sweep launched successfully in tmux**

- **Session name**: `n14_sweep_parallel`
- **Parallel workers**: 2
- **Total experiments**: 216
- **Best known**: 50 comparators (updated from 48)

## Key Configuration

### Experiment Parameters (SHORT runs)
- **Episodes**: 2,000 (vs 30,000 in full training)
- **Max steps**: 250 ⚠️ **UPDATED** (was 60 - too low!)
- **Buffer capacity**: 100,000
- **Epsilon decay**: 80,000 steps
- **Target update**: Every 1,000 steps

### Hyperparameter Grid (216 combinations)
- **Learning rate**: [1e-4, 3e-4, 5e-4]
- **Layer size**: [512, 768, 1024]
- **Num layers**: [3, 4, 5]
- **Batch size**: [256, 512]
- **End epsilon**: [0.02, 0.05]
- **Gamma**: [0.98, 0.99]

## What's Being Tracked

For each experiment, we track:
1. **Final best solution** (number of comparators)
2. **Gap from optimal** (distance from 50)
3. **Training loss** (last 100 episodes) - convergence indicator
4. **Q-values** (last 100 episodes) - policy confidence
5. **Rewards** (last 100 episodes) - overall performance

## How to Monitor

### Quick Status Check
```bash
cd /workspace/sortingnets/sortingnets
./sweep_status.sh
```

### Detailed Analysis
```bash
python3 analyze_sweep.py
```

### Real-time Monitoring (Attach to Tmux)
```bash
tmux attach -t n14_sweep_parallel

# Once inside:
# - Window 0: Auto-updating results monitor
# - Window 1-2: Running experiments
# - Window 3: Shell for manual commands
# 
# Detach with: Ctrl-b then d
# Switch windows: Ctrl-b then 0/1/2/3
```

## Expected Timeline

- **Per experiment**: ~20-40 minutes (with max_steps=250)
- **Parallel (2 workers)**: ~36-72 hours total
- Experiments may finish faster with early stopping

## What to Look For

### Good Signs
- ✅ Low `final_best` (close to 50)
- ✅ Stable/decreasing `avg_loss_last100`
- ✅ High `avg_q_last100` (confident policy)
- ✅ Improving rewards over time

### Warning Signs
- ⚠️ `final_best = inf` (no solution found)
- ⚠️ Very high loss (unstable training)
- ⚠️ Flat Q-values (not learning)

## Next Steps

1. **Wait for ~20-30 experiments** to complete
2. **Run analysis**: `python3 analyze_sweep.py`
3. **Identify patterns**: Which hyperparameters consistently work well?
4. **Select top 3-5 configs** for full training (30,000 episodes)
5. **Run full training** with best hyperparameters

## Files and Locations

```
/workspace/sortingnets/sortingnets/
├── sweep_n14/              # Results directory
│   ├── result_0.json       # Individual results
│   ├── result_1.json
│   └── ...
├── sweep_parallel.log      # Main log file
├── sweep_status.sh         # Quick status script
├── analyze_sweep.py        # Analysis tool
└── GRID_SWEEP_README.md    # Full documentation
```

## Troubleshooting

### Check if running
```bash
tmux list-sessions
```

### View logs
```bash
tail -f sweep_parallel.log
```

### GPU monitoring
```bash
nvidia-smi -l 5
```

### Restart if needed
```bash
tmux kill-session -t n14_sweep_parallel
./launch_sweep_parallel.sh 2
```

---

**Started**: Nov 11, 2025 at 11:31:19
**Configuration**: 2 parallel workers, max_steps=250
**Goal**: Find promising hyperparameters for n=14 sorting network training

