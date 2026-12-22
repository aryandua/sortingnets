#!/usr/bin/env python3
"""Compare the two benchmark approaches."""

import matplotlib.pyplot as plt
import numpy as np

# Original benchmark (averaged over many steps, varying state sizes)
original_n = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
original_times = [0.0628, 0.0565, 0.0598, 0.0611, 0.0657, 0.0633, 0.0669, 0.0708, 0.0708, 0.0867, 0.0605]

# First 3 steps benchmark (always at full state size 2^n)
first3_n = [4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14]
first3_times = [0.0683, 0.0676, 0.0681, 0.0663, 0.0679, 0.0683, 0.0682, 0.0693, 0.1006, 0.1167, 0.1235]

state_sizes = [2**n for n in original_n]

# Create comparison figure
fig, axes = plt.subplots(2, 2, figsize=(16, 12))

# Plot 1: Direct comparison - Linear scale
ax1 = axes[0, 0]
ax1.plot(original_n, original_times, 'bo-', linewidth=3, markersize=10, label='Original (avg over many steps)', alpha=0.7)
ax1.plot(first3_n, first3_times, 'rs-', linewidth=3, markersize=10, label='First 3 steps (full state)', alpha=0.7)
ax1.set_xlabel('n (number of elements)', fontsize=12, fontweight='bold')
ax1.set_ylabel('Time per transition (ms)', fontsize=12, fontweight='bold')
ax1.set_title('Comparison: Two Measurement Approaches', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)

# Plot 2: Log-log scale to see growth patterns
ax2 = axes[0, 1]
ax2.loglog(state_sizes, original_times, 'bo-', linewidth=3, markersize=10, label='Original', alpha=0.7)
ax2.loglog(state_sizes, first3_times, 'rs-', linewidth=3, markersize=10, label='First 3 steps', alpha=0.7)
ax2.set_xlabel('State Space Size (2^n)', fontsize=12, fontweight='bold')
ax2.set_ylabel('Time per transition (ms)', fontsize=12, fontweight='bold')
ax2.set_title('Log-Log Scale: Growth Comparison', fontsize=14, fontweight='bold')
ax2.legend(fontsize=11)
ax2.grid(True, alpha=0.3, which='both')

# Plot 3: Normalized growth (relative to n=4)
ax3 = axes[1, 0]
norm_original = [t / original_times[0] for t in original_times]
norm_first3 = [t / first3_times[0] for t in first3_times]
norm_state = [s / state_sizes[0] for s in state_sizes]

ax3.semilogy(original_n, norm_state, 'k--', linewidth=3, label='State Space (2^n)', alpha=0.5)
ax3.semilogy(original_n, norm_original, 'bo-', linewidth=3, markersize=8, label='Original (0.96x growth)', alpha=0.7)
ax3.semilogy(first3_n, norm_first3, 'rs-', linewidth=3, markersize=8, label='First 3 steps (1.81x growth)', alpha=0.7)
ax3.axhline(y=1, color='gray', linestyle=':', alpha=0.5)
ax3.set_xlabel('n (number of elements)', fontsize=12, fontweight='bold')
ax3.set_ylabel('Normalized Time (relative to n=4)', fontsize=12, fontweight='bold')
ax3.set_title('Normalized Growth: n=4 to n=14', fontsize=14, fontweight='bold')
ax3.legend(fontsize=11)
ax3.grid(True, alpha=0.3, which='both')

# Plot 4: Text explanation
ax4 = axes[1, 1]
ax4.axis('off')

# Calculate some stats
original_growth = original_times[-1] / original_times[0]
first3_growth = first3_times[-1] / first3_times[0]
state_growth = state_sizes[-1] / state_sizes[0]

avg_growth_original = np.mean([original_times[i+1]/original_times[i] for i in range(len(original_times)-1)])
avg_growth_first3 = np.mean([first3_times[i+1]/first3_times[i] for i in range(len(first3_times)-1)])

explanation = f"""
BENCHMARK COMPARISON (n=4 to n=14)

State Space Growth: {state_growth:.0f}x
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

ORIGINAL BENCHMARK:
• Method: Average over 1000 steps
• Problem: State tensor shrinks over time
• Result: {original_growth:.2f}x growth (nearly flat!)
• Per-step: {avg_growth_original:.3f}x growth rate
• Complexity: ~O(1) (misleading!)

FIRST 3 STEPS BENCHMARK:
• Method: Only measure steps 1-3
• Advantage: Always at full state size (2^n)
• Result: {first3_growth:.2f}x growth (visible scaling!)
• Per-step: {avg_growth_first3:.3f}x growth rate  
• Complexity: ~O(2^0.10*n)

KEY FINDINGS:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. GPU handles 2^n states very efficiently
   • 1000x state growth → only 1.8x time growth
   
2. Performance IS affected by state size
   • But MUCH better than naive O(2^n)
   • Parallel GPU ops + fancy indexing work well
   
3. Original benchmark was misleading
   • Averaged over collapsed states
   • Didn't reflect true 2^n scaling
   
4. Times flatten at n=4-11 then grow n≥12
   • Small state spaces fit in GPU cache
   • Larger ones show real scaling
"""

ax4.text(0.05, 0.95, explanation, transform=ax4.transAxes,
        fontsize=10, verticalalignment='top', family='monospace',
        bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))

plt.tight_layout()
plt.savefig('/workspace/adua/sortingnets/outputs/benchmark_comparison.png', dpi=150, bbox_inches='tight')
print("✅ Comparison saved to /workspace/adua/sortingnets/outputs/benchmark_comparison.png")

# Print detailed comparison table
print("\n" + "="*90)
print("DETAILED COMPARISON TABLE")
print("="*90)
print(f"{'n':<4} {'2^n':<8} {'Original (ms)':<15} {'First 3 (ms)':<15} {'Difference':<15}")
print("-"*90)
for i, n in enumerate(original_n):
    diff = ((first3_times[i] - original_times[i]) / original_times[i]) * 100
    print(f"{n:<4} {state_sizes[i]:<8} {original_times[i]:<15.4f} {first3_times[i]:<15.4f} {diff:>+7.1f}%")

print(f"\n{'Summary:':<4} {'1024x':<8} {original_growth:<15.2f}x {first3_growth:<15.2f}x")
print("="*90)





