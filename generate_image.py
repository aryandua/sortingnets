import numpy as np
import os

def generate_state_matrix(n):
    """Return an n x 2^n matrix where each column is a binary input."""
    num_inputs = 1 << n
    state = np.zeros((n, num_inputs), dtype=int)
    for x in range(num_inputs):
        bits = [(x >> i) & 1 for i in range(n)]
        state[:, x] = bits
    return state

def compress_state(state):
    """Compress each column of the matrix into an integer."""
    n, m = state.shape
    values = np.zeros(m, dtype=int)
    for col in range(m):
        # Convert binary column (top is LSB if you want consistency with your env)
        vec = state[:, col]
        val = sum((vec[i] << i) for i in range(n))
        values[col] = val
    return values

def apply_comparator_to_state(state, i, j):
    """Apply comparator (i, j) to the entire n x 2^n matrix."""
    new_state = state.copy()
    swap_mask = new_state[i] > new_state[j]
    new_state[i, swap_mask], new_state[j, swap_mask] = (
        new_state[j, swap_mask].copy(),
        new_state[i, swap_mask].copy(),
    )
    return new_state

def visualize_boolean_state(before, after, comparator, outdir="outputs"):
    """Save LaTeX visualization of boolean state matrices to file."""
    os.makedirs(outdir, exist_ok=True)
    
    n, m = before.shape
    output_lines = []
    
    # LaTeX document header
    output_lines.append(r"\documentclass{article}")
    output_lines.append(r"\usepackage{booktabs}")
    output_lines.append(r"\usepackage{xcolor}")
    output_lines.append(r"\usepackage{geometry}")
    output_lines.append(r"\geometry{landscape, margin=0.5in}")
    output_lines.append(r"\begin{document}")
    output_lines.append("")
    output_lines.append(r"\section*{Boolean State Visualization - Comparator " + f"({comparator[0]}, {comparator[1]})" + "}")
    output_lines.append("")
    
    # BEFORE table
    output_lines.append(r"\subsection*{Before}")
    output_lines.append(r"\begin{tabular}{c|" + "c" * m + "}")
    output_lines.append(r"\toprule")
    output_lines.append(r"Wire & " + " & ".join(str(i) for i in range(m)) + r" \\")
    output_lines.append(r"\midrule")
    for wire in range(n):
        output_lines.append(str(wire) + " & " + " & ".join(str(before[wire, inp]) for inp in range(m)) + r" \\")
    output_lines.append(r"\bottomrule")
    output_lines.append(r"\end{tabular}")
    output_lines.append("")
    
    # AFTER table
    output_lines.append(r"\subsection*{After}")
    output_lines.append(r"\begin{tabular}{c|" + "c" * m + "}")
    output_lines.append(r"\toprule")
    output_lines.append(r"Wire & " + " & ".join(str(i) for i in range(m)) + r" \\")
    output_lines.append(r"\midrule")
    for wire in range(n):
        # Highlight changed rows
        changed = not np.array_equal(before[wire], after[wire])
        if changed:
            output_lines.append(r"\rowcolor{yellow!30}")
        output_lines.append(str(wire) + " & " + " & ".join(str(after[wire, inp]) for inp in range(m)) + r" \\")
    output_lines.append(r"\bottomrule")
    output_lines.append(r"\end{tabular}")
    output_lines.append("")
    
    # Show which columns changed
    changed_cols = []
    for col in range(m):
        if not np.array_equal(before[:, col], after[:, col]):
            changed_cols.append(col)
    
    if changed_cols:
        output_lines.append(r"\vspace{1em}")
        output_lines.append(r"\textbf{Columns modified:} " + ", ".join(str(c) for c in changed_cols))
    
    output_lines.append("")
    output_lines.append(r"\end{document}")
    
    # Write to file
    filename = f"{outdir}/boolean_state_{comparator[0]}_{comparator[1]}.tex"
    with open(filename, 'w') as f:
        f.write("\n".join(output_lines))
    
    print(f"Saved: {filename}")


def visualize_compressed_state(before_ints, after_ints, comparator, outdir="outputs"):
    """Save LaTeX visualization of compressed integer states to file."""
    os.makedirs(outdir, exist_ok=True)
    
    m = len(before_ints)
    output_lines = []
    
    # LaTeX document header
    output_lines.append(r"\documentclass{article}")
    output_lines.append(r"\usepackage{booktabs}")
    output_lines.append(r"\usepackage{xcolor}")
    output_lines.append(r"\usepackage{geometry}")
    output_lines.append(r"\geometry{margin=1in}")
    output_lines.append(r"\begin{document}")
    output_lines.append("")
    output_lines.append(r"\section*{Compressed Integer State Visualization - Comparator " + f"({comparator[0]}, {comparator[1]})" + "}")
    output_lines.append("")
    
    # Table
    output_lines.append(r"\begin{tabular}{cccc}")
    output_lines.append(r"\toprule")
    output_lines.append(r"Input Index & Before & After & Changed \\")
    output_lines.append(r"\midrule")
    
    for i in range(m):
        changed = before_ints[i] != after_ints[i]
        if changed:
            output_lines.append(r"\rowcolor{yellow!30}")
        changed_text = r"\checkmark" if changed else ""
        output_lines.append(f"{i} & {before_ints[i]} & {after_ints[i]} & {changed_text} " + r"\\")
    
    output_lines.append(r"\bottomrule")
    output_lines.append(r"\end{tabular}")
    output_lines.append("")
    
    # Summary statistics
    num_changed = np.sum(before_ints != after_ints)
    output_lines.append(r"\vspace{1em}")
    output_lines.append("")
    output_lines.append(r"\textbf{Total inputs changed:} " + f"{num_changed} out of {m}")
    output_lines.append("")
    output_lines.append(r"\end{document}")
    
    # Write to file
    filename = f"{outdir}/compressed_state_{comparator[0]}_{comparator[1]}.tex"
    with open(filename, 'w') as f:
        f.write("\n".join(output_lines))
    
    print(f"Saved: {filename}")


# ------------------
# Example usage
# ------------------
if __name__ == "__main__":
    n = 4
    comparator = (1, 3)  # example action

    before = generate_state_matrix(n)
    after = apply_comparator_to_state(before, *comparator)

    before_ints = compress_state(before)
    after_ints = compress_state(after)

    visualize_boolean_state(before, after, comparator)
    visualize_compressed_state(before_ints, after_ints, comparator)

    print("\nLaTeX visualizations saved to outputs/")