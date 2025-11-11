#!/usr/bin/env python3
"""Quick validation run for n=14 to check if approach finds solutions."""

import torch
from deepq_n import QNetwork, ReplayBuffer
from sorting_network_env import SortingNetwork
from trainer import train_dqn

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    n = 14
    best_known = 48
    
    print("="*70)
    print(f"VALIDATION RUN: Sorting Network n={n}")
    print("="*70)
    print("Goal: Check if approach can find ANY solution for n=14")
    print("Running 2000 episodes to see if we get initial solutions")
    print("="*70)
    print()
    
    env = SortingNetwork(num_inputs=n, best_known=best_known, device=device, return_gpu_tensors=True)
    
    input_dim = env.observation_space.shape[0]
    output_dim = env.action_space.n
    
    print(f"Environment: {input_dim:,} obs, {output_dim} actions")
    
    # Reduced network size for faster validation
    qnet = QNetwork(input_dim, output_dim, layer_size=768, num_layers=4).to(device)
    target_qnet = QNetwork(input_dim, output_dim, layer_size=768, num_layers=4).to(device)
    target_qnet.load_state_dict(qnet.state_dict())
    
    total_params = sum(p.numel() for p in qnet.parameters())
    print(f"Q-Network: {total_params:,} parameters")
    print()
    
    # Quick validation run
    num_episodes = 2000
    max_steps = best_known * 2
    
    print(f"Validation config: {num_episodes} episodes, max {max_steps} steps")
    print()
    
    rewards_history, losses_history, q_values_history = train_dqn(
        env, qnet, target_qnet,
        num_episodes=num_episodes,
        max_steps_per_episode=max_steps,
        batch_size=512,
        gamma=0.99,
        lr=5e-4,  # Slightly higher LR for faster initial learning
        buffer_capacity=100000,
        start_epsilon=1.0,
        end_epsilon=0.05,  # Higher end epsilon for more exploration
        epsilon_decay_steps=100000,  # Faster decay for validation
        target_update_freq=1000,
        learning_frequency=4,
        use_mixed_precision=True,
        device=device,
        save_freq=100000,
        checkpoint_path="validation_n14"
    )
    
    print("\n" + "="*70)
    print("VALIDATION RESULTS")
    print("="*70)
    print(f"Best found: {env.best_found} comparators")
    print(f"Target: {best_known} comparators")
    print()
    
    if env.best_found == float('inf'):
        print("❌ FAILED: No solution found after 2000 episodes")
        print("   → The approach may not work well for n=14 with current config")
        print("   → Consider trying intermediate sizes (n=8, n=10) first")
        print("   → Or need significantly more exploration/different approach")
    elif env.best_found > best_known * 2:
        print(f"⚠️  WEAK: Found solution with {env.best_found} comparators")
        print(f"   → That's {env.best_found - best_known} away from optimal")
        print(f"   → Gap is {100*(env.best_found - best_known)/best_known:.1f}% above target")
        print("   → Might converge with more training, but will be slow")
    elif env.best_found > best_known * 1.5:
        print(f"⚙️  MODERATE: Found solution with {env.best_found} comparators")
        print(f"   → Gap: {env.best_found - best_known} comparators from optimal")
        print("   → Shows promise, likely needs more episodes")
    elif env.best_found > best_known:
        print(f"✓ GOOD: Found solution with {env.best_found} comparators")
        print(f"   → Only {env.best_found - best_known} away from optimal")
        print("   → Approach is working, extended training may find optimal")
    else:
        print(f"✅ EXCELLENT: Found optimal or better! {env.best_found} ≤ {best_known}")
    
    print()
    if env.best_actions:
        print(f"Best sequence ({len(env.best_actions)} comparators):")
        for i, (a, b) in enumerate(env.best_actions[:10], 1):
            print(f"  {i}. Compare-swap({a}, {b})")
        if len(env.best_actions) > 10:
            print(f"  ... ({len(env.best_actions) - 10} more)")

