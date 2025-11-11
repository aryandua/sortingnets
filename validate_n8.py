#!/usr/bin/env python3
"""Quick validation run for n=8 to check if approach finds solutions."""

import torch
from deepq_n import QNetwork, ReplayBuffer
from sorting_network_env import SortingNetwork
from trainer import train_dqn

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    n = 4
    best_known = 5  # Best known solution for n=8
    
    print("="*70)
    print(f"VALIDATION RUN: Sorting Network n={n}")
    print("="*70)
    print("Goal: Check if approach can find ANY solution for n=8")
    print("Running 3000 episodes - faster test before n=14")
    print("="*70)
    print()
    
    env = SortingNetwork(num_inputs=n, best_known=best_known, device=device, return_gpu_tensors=True)
    
    input_dim = env.observation_space.shape[0]  # 2^8 * 8 = 2,048 floats
    output_dim = env.action_space.n  # C(8,2) = 28 actions
    
    print(f"Environment: {input_dim:,} obs, {output_dim} actions")
    
    # Network sized appropriately for n=8
    qnet = QNetwork(input_dim, output_dim, layer_size=256, num_layers=2).to(device)
    target_qnet = QNetwork(input_dim, output_dim, layer_size=256, num_layers=2).to(device)
    target_qnet.load_state_dict(qnet.state_dict())
    
    total_params = sum(p.numel() for p in qnet.parameters())
    print(f"Q-Network: {total_params:,} parameters")
    print()
    
    # Validation run with good exploration
    num_episodes = 3000
    max_steps = best_known * 10  # Max 38 steps
    
    print(f"Validation config: {num_episodes} episodes, max {max_steps} steps")
    print()
    
    rewards_history, losses_history, q_values_history = train_dqn(
        env, qnet, target_qnet,
        num_episodes=num_episodes,
        max_steps_per_episode=max_steps,
        batch_size=256,
        gamma=0.99,
        lr=1e-4,
        buffer_capacity=100000,
        start_epsilon=1.0,
        end_epsilon=0.02,
        epsilon_decay_steps=120000,  # Slower decay for exploration
        target_update_freq=1000,
        learning_frequency=4,
        use_mixed_precision=True,
        device=device,
        save_freq=100000,
        checkpoint_path="validation_n8"
    )
    
    print("\n" + "="*70)
    print("VALIDATION RESULTS - n=8")
    print("="*70)
    print(f"Best found: {env.best_found} comparators")
    print(f"Target: {best_known} comparators")
    print()
    
    if env.best_found == float('inf'):
        print("❌ FAILED: No solution found after 3000 episodes")
        print("   → The approach may not scale even to n=8")
        print("   → Major issues with the learning approach")
    elif env.best_found > best_known * 2:
        print(f"⚠️  WEAK: Found solution with {env.best_found} comparators")
        print(f"   → That's {env.best_found - best_known} away from optimal")
        print(f"   → Gap is {100*(env.best_found - best_known)/best_known:.1f}% above target")
        print("   → Approach struggles even with n=8, n=14 unlikely to work")
    elif env.best_found > best_known * 1.5:
        print(f"⚙️  MODERATE: Found solution with {env.best_found} comparators")
        print(f"   → Gap: {env.best_found - best_known} comparators from optimal")
        print("   → Shows some capability, but n=14 will be much harder")
    elif env.best_found > best_known:
        print(f"✓ GOOD: Found solution with {env.best_found} comparators")
        print(f"   → Only {env.best_found - best_known} away from optimal")
        print("   → Approach works for n=8! n=14 is promising but harder")
    else:
        print(f"✅ EXCELLENT: Found optimal or better! {env.best_found} ≤ {best_known}")
        print("   → Approach scales well! n=14 worth pursuing")
    
    print()
    if env.best_actions:
        print(f"Best sequence ({len(env.best_actions)} comparators):")
        for i, (a, b) in enumerate(env.best_actions, 1):
            print(f"  {i}. Compare-swap({a}, {b})")

