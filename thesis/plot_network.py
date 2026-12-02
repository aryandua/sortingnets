#!/usr/bin/env python3
"""Plot the provided sorting network."""

from visualize_network import visualize_network_ascii, visualize_network_matplotlib

# The 14-input sorting network with 51 comparators
best_actions = [
    (6, 7), (3, 4), (2, 13), (5, 8), (0, 11), (9, 10), (1, 12), (2, 3), 
    (4, 13), (5, 6), (0, 9), (10, 11), (7, 8), (1, 5), (0, 2), (3, 9), 
    (4, 10), (8, 12), (5, 6), (11, 13), (7, 8), (2, 5), (6, 9), (3, 7), 
    (8, 11), (4, 6), (7, 10), (0, 1), (1, 3), (2, 4), (12, 13), (9, 11), 
    (10, 12), (3, 4), (9, 10), (5, 8), (5, 7), (6, 8), (7, 9), (4, 6), 
    (1, 2), (6, 7), (2, 3), (11, 12), (10, 11), (8, 10), (4, 5), (3, 4), 
    (5, 6), (8, 9), (7, 8)
]

n = 14

print("=" * 80)
print(f"Sorting Network Visualization for n={n}")
print(f"Total comparators: {len(best_actions)}")
print("=" * 80)
print()

# ASCII visualization
print("ASCII Visualization:")
print("-" * 80)
visualize_network_ascii(best_actions, n)

# Matplotlib visualization
print("\nCreating matplotlib visualization...")
output_path = "sorting_network_51_comparators.png"
visualize_network_matplotlib(
    best_actions, 
    n, 
    title=f"14-Input Sorting Network (51 Comparators)",
    save_path=output_path,
    show=False  # Set to False to avoid blocking in non-interactive environments
)

print(f"\n✓ Saved visualization to: {output_path}")
print("\nYou can view the image file 'sorting_network_51_comparators.png'")



