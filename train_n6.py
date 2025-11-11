#!/usr/bin/env python3
"""Train sorting network for n=6 inputs."""

import torch
from deepq_n import QNetwork, ReplayBuffer
from sorting_network_env import SortingNetwork
from trainer import train_dqn

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    n = 6
    best_known = 12  # Best known solution for n=6
    
    print("="*70)
    print(f"Training Sorting Network for n={n}")
    print("="*70)
    print(f"  Inputs (n): {n}")
    print(f"  Best known solution: {best_known} comparators")
    print(f"  Device: {device}")
    print()
    
    # Enable GPU tensor returns for better performance
    env = SortingNetwork(num_inputs=n, best_known=best_known, device=device, return_gpu_tensors=True)
    
    input_dim = env.observation_space.shape[0]  # 2^6 * 6 = 384 floats
    output_dim = env.action_space.n  # C(6,2) = 15 actions
    
    print(f"Environment setup:")
    print(f"  Observation size: {input_dim:,} floats ({input_dim*4/1024:.2f} KB)")
    print(f"  Action space: {output_dim} possible comparators")
    print()
    
    # Larger network for better representation learning
    qnet = QNetwork(input_dim, output_dim, layer_size=512, num_layers=4).to(device)
    target_qnet = QNetwork(input_dim, output_dim, layer_size=512, num_layers=4).to(device)
    target_qnet.load_state_dict(qnet.state_dict())
    
    # Count parameters
    total_params = sum(p.numel() for p in qnet.parameters())
    print(f"Q-Network: {total_params:,} parameters")
    print()
    
    # Training parameters optimized for n=6
    num_episodes = 10000  # More episodes for better exploration
    max_steps = best_known * 2  # Max 24 steps
    batch_size = 256
    lr = 5e-4
    epsilon_decay_steps = 150000  # Slower decay for more exploration
    
    print(f"Training configuration:")
    print(f"  Episodes: {num_episodes}")
    print(f"  Max steps per episode: {max_steps}")
    print(f"  Batch size: {batch_size}")
    print(f"  Learning rate: {lr}")
    print(f"  Epsilon decay steps: {epsilon_decay_steps}")
    print("="*70)
    print()
    
    rewards_history, losses_history, q_values_history = train_dqn(
        env, qnet, target_qnet,
        num_episodes=num_episodes,
        max_steps_per_episode=max_steps,
        batch_size=batch_size,
        gamma=0.99,
        lr=lr,
        buffer_capacity=100000,
        start_epsilon=1.0,
        end_epsilon=0.02,  # Higher minimum exploration
        epsilon_decay_steps=epsilon_decay_steps,
        target_update_freq=1000,  # Less frequent for stability
        learning_frequency=4,
        use_mixed_precision=True,
        device=device,
        save_freq=1000,
        checkpoint_path="checkpoints_n6"
    )
    
    print("\n" + "="*70)
    print("Training completed!")
    print("="*70)
    print(f"Best discovered: {env.best_found} comparators")
    print(f"Target (best known): {best_known} comparators")
    
    if env.best_found <= best_known:
        print("✅ SUCCESS: Found optimal or better solution!")
    else:
        print(f"❌ Gap: {env.best_found - best_known} comparators from optimal")
    
    print(f"\nBest actions sequence ({len(env.best_actions)} comparators):")
    for i, (a, b) in enumerate(env.best_actions, 1):
        print(f"  {i}. Compare-swap({a}, {b})")
    
    # Save final model
    final_checkpoint = {
        'qnet_state_dict': qnet.state_dict(),
        'target_qnet_state_dict': target_qnet.state_dict(),
        'best_found': env.best_found,
        'best_actions': env.best_actions,
        'rewards_history': rewards_history,
        'n': n,
        'best_known': best_known,
    }
    torch.save(final_checkpoint, "checkpoints_n6/final_model_n6.pt")
    print(f"\nFinal model saved to checkpoints_n6/final_model_n6.pt")

