#!/usr/bin/env python3
"""Example script showing different ways to use the trained model."""

from play_with_model import ModelPlayer


def example_1_basic_usage():
    """Example 1: Load model and run a single episode."""
    print("\n" + "="*70)
    print("EXAMPLE 1: Basic Usage")
    print("="*70)
    
    # Load the trained model
    player = ModelPlayer("checkpoints/checkpoint_ep51000.pt")
    
    # Run one episode
    actions, reward, success = player.run_episode(
        max_steps=100,
        greedy=True,
        verbose=False
    )
    
    print(f"\nResult: {'SUCCESS' if success else 'FAILED'}")
    print(f"Actions taken: {len(actions)}")
    print(f"Total reward: {reward:.2f}")
    print(f"\nFirst 5 comparators: {actions[:5]}")


def example_2_test_performance():
    """Example 2: Test model performance over multiple episodes."""
    print("\n" + "="*70)
    print("EXAMPLE 2: Performance Testing")
    print("="*70)
    
    player = ModelPlayer("checkpoints/checkpoint_ep51000.pt")
    
    # Test 30 episodes
    stats = player.test_multiple_episodes(
        num_episodes=30,
        max_steps=100,
        greedy=True
    )
    
    print(f"\nBest result: {stats['best_length']} comparators")
    print(f"Success rate: {stats['success_rate']*100:.1f}%")


def example_3_analyze_qvalues():
    """Example 3: Analyze Q-values for decision making."""
    print("\n" + "="*70)
    print("EXAMPLE 3: Q-Value Analysis")
    print("="*70)
    
    import torch
    
    player = ModelPlayer("checkpoints/checkpoint_ep51000.pt")
    
    # Get initial state
    state, _ = player.env.reset()
    state_np = state.cpu().numpy()
    state_length = len(state_np)
    
    # Get Q-values for all actions
    q_values = player.get_q_values(state, torch.tensor([state_length]))
    q_values = q_values[0]  # Remove batch dimension
    
    # Find top 5 actions
    import numpy as np
    top_5_indices = np.argsort(q_values)[-5:][::-1]
    
    print("\nTop 5 actions by Q-value:")
    for rank, action_idx in enumerate(top_5_indices, 1):
        action_pair = player.env.action_pairs[action_idx]
        q_val = q_values[action_idx]
        print(f"  {rank}. Compare({action_pair[0]:2d}, {action_pair[1]:2d}): Q-value = {q_val:.4f}")
    
    # Select best action
    best_action = player.select_greedy_action(state, torch.tensor([state_length]))
    best_pair = player.env.action_pairs[best_action]
    print(f"\nBest action: Compare({best_pair[0]}, {best_pair[1]})")


def example_4_compare_checkpoints():
    """Example 4: Compare different checkpoints."""
    print("\n" + "="*70)
    print("EXAMPLE 4: Compare Different Checkpoints")
    print("="*70)
    
    checkpoints = [
        "checkpoints/checkpoint_ep10000.pt",
        "checkpoints/checkpoint_ep51000.pt",
        "checkpoints/checkpoint_ep100000.pt"
    ]
    
    for ckpt_path in checkpoints:
        try:
            print(f"\n--- Testing {ckpt_path} ---")
            player = ModelPlayer(ckpt_path)
            
            # Quick test with 10 episodes
            stats = player.test_multiple_episodes(
                num_episodes=10,
                max_steps=100,
                greedy=True
            )
            
            print(f"Training episode: {player.episode}")
            print(f"Best found during training: {player.best_found}")
            print(f"Current performance: {stats['best_length']} comparators (best in test)")
            print(f"Success rate: {stats['success_rate']*100:.1f}%")
        except FileNotFoundError:
            print(f"  Checkpoint not found: {ckpt_path}")


def example_5_step_by_step():
    """Example 5: Manual step-by-step control."""
    print("\n" + "="*70)
    print("EXAMPLE 5: Manual Step-by-Step Control")
    print("="*70)
    
    import torch
    
    player = ModelPlayer("checkpoints/checkpoint_ep51000.pt")
    
    # Reset environment
    state, _ = player.env.reset()
    total_reward = 0
    step = 0
    
    print("\nRunning manual episode (first 10 steps):")
    
    while step < 10:
        # Get state info
        state_np = state.cpu().numpy()
        state_length = len(state_np)
        
        # Get Q-values
        q_values = player.get_q_values(state, torch.tensor([state_length]))
        
        # Select action
        action = player.select_greedy_action(state, torch.tensor([state_length]))
        action_pair = player.env.action_pairs[action]
        
        # Take step
        next_state, reward, done = player.env.step(action)
        total_reward += reward
        step += 1
        
        print(f"  Step {step}: Compare({action_pair[0]:2d}, {action_pair[1]:2d}) "
              f"-> state: {state_length} -> {len(next_state.cpu().numpy())}, "
              f"reward: {reward:.2f}")
        
        if done:
            print(f"\n✅ Completed in {step} steps!")
            break
        
        state = next_state
    
    if not done:
        print(f"\n(Episode continues... stopped at step {step})")


def main():
    """Run all examples."""
    print("="*70)
    print("Model Usage Examples")
    print("="*70)
    print("\nThis script demonstrates various ways to use the trained model.")
    print("You can run individual examples by importing them.")
    
    # Run examples
    example_1_basic_usage()
    example_2_test_performance()
    example_3_analyze_qvalues()
    example_4_compare_checkpoints()
    example_5_step_by_step()
    
    print("\n" + "="*70)
    print("All examples completed!")
    print("="*70)
    print("\nFor interactive exploration, run:")
    print("  python3 play_with_model.py")


if __name__ == "__main__":
    main()

