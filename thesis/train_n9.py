#!/usr/bin/env python3
"""Train sorting network for n=6 inputs."""

import argparse
import torch
from deepq_n import QNetwork, ReplayBuffer
from sorting_network_env import SortingNetwork
from trainer import train_dqn

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=10000)
    parser.add_argument("--save-freq", type=int, dest="save_freq", default=1000)
    parser.add_argument("--checkpoint", type=str, default="checkpoints_n9")
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--batch-size", type=int, dest="batch_size", default=32)
    parser.add_argument("--epsilon-decay-steps", type=int, dest="epsilon_decay_steps", default=100000)
    parser.add_argument("--end-epsilon", type=float, dest="end_epsilon", default=0.10)
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")
    
    n = 9
    best_known = 25  # Best known solution for n=9
    
    print("="*70)
    print(f"Training Sorting Network for n={n}")
    print("="*70)
    print(f"  Inputs (n): {n}")
    print(f"  Best known solution: {best_known} comparators")
    print(f"  Device: {device}")
    print()
    
    env = SortingNetwork(num_inputs=n, best_known=best_known, device=device)
    
    input_dim = env.observation_space.shape[0]  # 2^9 * 9 = 2,048 floats
    output_dim = env.action_space.n  # C(9,2) = 36 actions
    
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

    # result, env, agent = tryWithHP(networkSize=9, bestKnown=25, layers=3, layerSize=512, policy=MaxBoltzmannQPolicy(),
    #                   memory=SequentialMemory(limit=10000, window_length=1), warmup=2000, tm_update=1e-2, lr=2e-5,
    #                   steps=1000000, max_ep_steps=None, NL_activation="relu", return_agent=True)

    
    # Training parameters optimized for n=9
    num_episodes = args.episodes  # Allow override via CLI
    max_steps = 200
    batch_size = args.batch_size
    lr = args.lr
    epsilon_decay_steps = args.epsilon_decay_steps  # Slower decay for more exploration
    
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
        end_epsilon=args.end_epsilon,  # Keep more exploration throughout training
        epsilon_decay_steps=epsilon_decay_steps,
        target_update_freq=1000,  # Less frequent for stability
        learning_frequency=4,
        use_mixed_precision=True,
        device=device,
        save_freq=args.save_freq,
        checkpoint_path=args.checkpoint,
        min_buffer_size=5000,
        mask_invalid_actions_in_targets=True,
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
    torch.save(final_checkpoint, f"{args.checkpoint}/final_model_n9.pt")
    print(f"\nFinal model saved to {args.checkpoint}/final_model_n9.pt")

