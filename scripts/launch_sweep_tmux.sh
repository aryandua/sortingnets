#!/bin/bash
# Launch grid sweep in tmux for n=14 hyperparameter tuning

SESSION_NAME="n14_sweep"
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"

# Check if session already exists
if tmux has-session -t $SESSION_NAME 2>/dev/null; then
    echo "Session $SESSION_NAME already exists. Attaching..."
    tmux attach -t $SESSION_NAME
    exit 0
fi

# Create new tmux session
echo "Creating tmux session: $SESSION_NAME"
tmux new-session -d -s $SESSION_NAME -c $SCRIPT_DIR

# Rename first window
tmux rename-window -t $SESSION_NAME:0 "sweep"

# Run the grid sweep in the first window
tmux send-keys -t $SESSION_NAME:0 "cd $SCRIPT_DIR" C-m
tmux send-keys -t $SESSION_NAME:0 "echo 'Starting grid sweep for n=14...'" C-m
tmux send-keys -t $SESSION_NAME:0 "echo 'Total configurations: 216 (3 lr × 3 layer_size × 3 num_layers × 2 batch_size × 2 end_epsilon × 2 gamma)'" C-m
tmux send-keys -t $SESSION_NAME:0 "echo 'Each experiment: 2000 episodes, max_steps=60'" C-m
tmux send-keys -t $SESSION_NAME:0 "echo ''" C-m
tmux send-keys -t $SESSION_NAME:0 "python3 grid_sweep_n14.py 2>&1 | tee sweep_n14.log" C-m

# Create second window for monitoring results
tmux new-window -t $SESSION_NAME:1 -n "monitor"
tmux send-keys -t $SESSION_NAME:1 "cd $SCRIPT_DIR" C-m
tmux send-keys -t $SESSION_NAME:1 "echo 'Results monitoring window'" C-m
tmux send-keys -t $SESSION_NAME:1 "echo 'Run: python3 analyze_sweep.py'" C-m
tmux send-keys -t $SESSION_NAME:1 "echo 'Or: watch -n 10 python3 analyze_sweep.py'" C-m

# Create third window for interactive use
tmux new-window -t $SESSION_NAME:2 -n "shell"
tmux send-keys -t $SESSION_NAME:2 "cd $SCRIPT_DIR" C-m

# Select first window
tmux select-window -t $SESSION_NAME:0

# Attach to session
echo ""
echo "Tmux session created successfully!"
echo ""
echo "To attach: tmux attach -t $SESSION_NAME"
echo "To detach: Ctrl-b then d"
echo ""
echo "Windows:"
echo "  0 (sweep)   - Running grid sweep"
echo "  1 (monitor) - For monitoring results"
echo "  2 (shell)   - Interactive shell"
echo ""
echo "Navigation:"
echo "  Ctrl-b then 0/1/2 - Switch between windows"
echo "  Ctrl-b then n/p   - Next/previous window"
echo ""

tmux attach -t $SESSION_NAME

