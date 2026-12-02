#!/usr/bin/env python3
"""Simple demo script to test the trained sorting network model."""

import sys
from play_with_model import ModelPlayer


def main():
    checkpoint_path = sys.argv[1] if len(sys.argv) > 1 else "checkpoints/checkpoint_ep51000.pt"
    
    print("="*70)
    print("Sorting Network Model Demo")
    print("="*70)
    
    # Load the model
    player = ModelPlayer(checkpoint_path)
    
    # Show the best solution from training
    player.visualize_best_solution()
    
    # Run a single episode with detailed output
    print("\n" + "="*70)
    print("Demo 1: Running a single episode with detailed output")
    print("="*70)
    actions, reward, success = player.run_episode(max_steps=100, greedy=True, verbose=True)
    
    # Show Q-values for initial state
    print("\n" + "="*70)
    print("Demo 2: Top 20 Q-values for initial state")
    print("="*70)
    player.compare_q_values()
    
    # Test multiple episodes
    print("\n" + "="*70)
    print("Demo 3: Testing 20 episodes")
    print("="*70)
    stats = player.test_multiple_episodes(num_episodes=20, max_steps=100, greedy=True)
    
    print("\n" + "="*70)
    print("Demo Complete!")
    print("="*70)
    print("\nTo enter interactive mode, run:")
    print(f"  python3 play_with_model.py {checkpoint_path}")


if __name__ == "__main__":
    main()

