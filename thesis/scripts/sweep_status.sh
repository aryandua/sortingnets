#!/bin/bash
# Quick status check for grid sweep

SWEEP_DIR="sweep_n14"
TOTAL=216

echo "=================================="
echo "N=14 Grid Sweep Status"
echo "=================================="
echo ""

# Check if tmux session is running
if tmux has-session -t n14_sweep_parallel 2>/dev/null; then
    echo "✓ Tmux session is running: n14_sweep_parallel"
    echo "  To attach: tmux attach -t n14_sweep_parallel"
else
    echo "✗ Tmux session not found"
fi
echo ""

# Count completed experiments
if [ -d "$SWEEP_DIR" ]; then
    COMPLETED=$(ls -1 $SWEEP_DIR/result_*.json 2>/dev/null | wc -l)
    PROGRESS=$((100 * COMPLETED / TOTAL))
    
    echo "Progress: $COMPLETED/$TOTAL experiments completed ($PROGRESS%)"
    echo ""
    
    if [ $COMPLETED -gt 0 ]; then
        echo "Running analysis of current results..."
        echo ""
        python3 analyze_sweep.py
    fi
else
    echo "Sweep directory not found - experiments starting up..."
fi

echo ""
echo "=================================="
echo "To monitor in real-time:"
echo "  tmux attach -t n14_sweep_parallel"
echo ""
echo "To run this status check again:"
echo "  ./sweep_status.sh"
echo "=================================="

