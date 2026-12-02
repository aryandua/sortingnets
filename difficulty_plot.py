import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).parent / 'scripts'))
from plot_style import setup_plot_style, COLORS

# Apply consistent styling
setup_plot_style()

# --- Minimal known comparator counts S(n) for n = 1..16 ---
S =  [0, 1, 3, 5, 9, 12, 16, 19, 25, 29, 35, 39, 45, 51, 56, 60]
n_vals = np.arange(2, 17)
S_vals = np.array(S[1:])  # drop n=1

def n_choose_2(n):
    return n * (n - 1) // 2

# Search space = (n choose 2)^S(n)
branching = np.array([n_choose_2(n) for n in n_vals])
log10_state = S_vals * np.log10(branching)
state_space = 10 ** log10_state

# Helper: map RL task to closest n-intercept on sorting-net curve
def best_n_for_value(v):
    logv = np.log10(v)
    idx = np.argmin(np.abs(log10_state - logv))
    return int(n_vals[idx])

# Approx RL domain state-space magnitudes
rl_defs = {
    "CartPole Search Space":        1e4,
    "Atari Pong Search Space":      1e7,
    "Rubik's Cube Search Space":    4e19,
    "Estimated Games of Chess":           1e120,
    "Estimated Atoms in Observable Universe": 1e80,
}

# Map RL tasks to nearest intercept n
rl_tasks = {
    name: {"n": best_n_for_value(v), "state_space": v}
    for name, v in rl_defs.items()
}

# --- Plot ---
plt.figure(figsize=(10, 6))
plt.plot(n_vals, state_space, marker='o', linewidth=2, markersize=8, color=COLORS[0])
plt.yscale('log')
plt.xlabel("Sorting Network Size (n)")
plt.ylabel("Search / State Space Size (log scale)")
plt.title("Sorting-Network Search Space Contextualized")
plt.grid(True, alpha=0.3)

# Overlay RL tasks
for idx, (name, info) in enumerate(rl_tasks.items()):
    plt.scatter(info["n"], info["state_space"], marker='x', s=100, color=COLORS[(idx+1) % len(COLORS)], linewidth=2)
    plt.text(info["n"] + 0.15, info["state_space"], name, fontsize=9)

plt.tight_layout()
plt.show()

plt.savefig("difficulty_plot.png")