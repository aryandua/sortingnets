#!/bin/bash
# Launch grid sweep in parallel using tmux for n=14 hyperparameter tuning

SESSION_NAME="n14_sweep_parallel"
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
NUM_PARALLEL=${1:-4}  # Default to 4 parallel experiments
TOTAL_EXPERIMENTS=216  # 3*3*3*2*2*2

echo "Grid Sweep Parallel Launcher"
echo "============================="
echo "Total experiments: $TOTAL_EXPERIMENTS"
echo "Parallel workers: $NUM_PARALLEL"
echo "Session name: $SESSION_NAME"
echo ""

# Check if session already exists
if tmux has-session -t $SESSION_NAME 2>/dev/null; then
    echo "Session $SESSION_NAME already exists."
    read -p "Kill and recreate? (y/n) " -n 1 -r
    echo
    if [[ $REPLY =~ ^[Yy]$ ]]; then
        tmux kill-session -t $SESSION_NAME
    else
        echo "Attaching to existing session..."
        tmux attach -t $SESSION_NAME
        exit 0
    fi
fi

# Create new tmux session
echo "Creating tmux session: $SESSION_NAME"
tmux new-session -d -s $SESSION_NAME -c $SCRIPT_DIR

# Rename first window for monitoring
tmux rename-window -t $SESSION_NAME:0 "monitor"
tmux send-keys -t $SESSION_NAME:0 "cd $SCRIPT_DIR" C-m
tmux send-keys -t $SESSION_NAME:0 "clear" C-m
tmux send-keys -t $SESSION_NAME:0 "echo '=== Grid Sweep Monitor ==='" C-m
tmux send-keys -t $SESSION_NAME:0 "echo 'Running $TOTAL_EXPERIMENTS experiments with $NUM_PARALLEL parallel workers'" C-m
tmux send-keys -t $SESSION_NAME:0 "echo ''" C-m
tmux send-keys -t $SESSION_NAME:0 "watch -n 30 python3 analyze_sweep.py" C-m

# Create worker windows
for i in $(seq 0 $((NUM_PARALLEL-1))); do
    window_num=$((i+1))
    tmux new-window -t $SESSION_NAME:$window_num -n "worker$i"
    tmux send-keys -t $SESSION_NAME:$window_num "cd $SCRIPT_DIR" C-m
    tmux send-keys -t $SESSION_NAME:$window_num "clear" C-m
done

# Launch parallel worker script
tmux send-keys -t $SESSION_NAME:1 "# Worker coordinator - launching experiments..." C-m
tmux send-keys -t $SESSION_NAME:1 "python3 -u run_parallel_sweep.py $NUM_PARALLEL 2>&1 | tee sweep_parallel.log" C-m

# Create shell window
tmux new-window -t $SESSION_NAME:$((NUM_PARALLEL+1)) -n "shell"
tmux send-keys -t $SESSION_NAME:$((NUM_PARALLEL+1)) "cd $SCRIPT_DIR" C-m

# Select monitor window
tmux select-window -t $SESSION_NAME:0

echo ""
echo "Tmux session created successfully!"
echo ""
echo "To attach: tmux attach -t $SESSION_NAME"
echo "To detach: Ctrl-b then d"
echo ""
echo "Windows:"
echo "  0 (monitor) - Real-time results monitoring"
echo "  1-$NUM_PARALLEL (workers) - Parallel experiment execution"
echo "  $((NUM_PARALLEL+1)) (shell)   - Interactive shell"
echo ""
echo "Navigation:"
echo "  Ctrl-b then 0/1/2/... - Switch between windows"
echo "  Ctrl-b then n/p       - Next/previous window"
echo ""

tmux attach -t $SESSION_NAME

