#!/usr/bin/env python3
"""
Test the n=14 checkpoint model on smaller environments (n=4 to n=13).
The model expects n=14 action space but we feed it smaller state spaces.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import List, Tuple

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np

from deepq_n import MLPQNetwork
from sorting_network_env import SortingNetwork


def load_n14_model(checkpoint_path: str, device: str = "cuda"):
    """Load n=14 model from checkpoint."""
    print(f"Loading n=14 checkpoint: {checkpoint_path}")
    ckpt = torch.load(checkpoint_path, map_location=device)
    
    # Extract model architecture from checkpoint
    sd = ckpt['qnet_state_dict']
    embed_dim = sd['embedding.weight'].shape[1]
    action_space_n14 = sd['linear_proj.weight'].shape[0]
    
    # Count MLP layers
    mlp_layer_indices = [int(k.split('.')[1]) for k in sd.keys() 
                         if k.startswith('mlp.') and '.weight' in k]
    if mlp_layer_indices:
        num_mlp_layers = len(mlp_layer_indices)
        hidden_dims = [sd[f'mlp.{i}.weight'].shape[0] for i in mlp_layer_indices]
    else:
        num_mlp_layers = 0
        hidden_dims = []
    
    print(f"\nModel Architecture (n=14):")
    print(f"  Embedding dim: {embed_dim}")
    print(f"  Action space: {action_space_n14}")
    print(f"  MLP layers: {num_mlp_layers}")
    print(f"  Hidden dims: {hidden_dims}")
    
    # Create model with n=14 architecture
    model = MLPQNetwork(
        n=14,
        action_space=action_space_n14,
        embed_dim=embed_dim,
        mlp_layers=num_mlp_layers,
        hidden_dims=hidden_dims if hidden_dims else None
    ).to(device)
    
    model.load_state_dict(sd)
    model.eval()
    
    print(f"\n✅ Model loaded successfully!")
    print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model, ckpt


def map_n13_action_to_n14(action_idx_n13: int, n13_action_pairs: List[Tuple[int, int]]) -> int:
    """
    Map an n=13 action index to its corresponding n=14 action index.
    Since n=13 actions are a subset of n=14 actions (wires 0-12), we just need
    to find the same pair in the n=14 action space.
    """
    # Get the (i, j) pair for n=13
    pair_n13 = n13_action_pairs[action_idx_n13]
    
    # In n=14, the action pairs are ordered: (0,1), (0,2), ..., (0,13), (1,2), ..., (12,13)
    # For n=13, we have: (0,1), (0,2), ..., (0,12), (1,2), ..., (11,12)
    # The mapping is straightforward since n=13 pairs are just the first C(13,2)=78 pairs
    i, j = pair_n13
    n14_action_idx = 0
    for a in range(14):
        for b in range(a + 1, 14):
            if a == i and b == j:
                return n14_action_idx
            n14_action_idx += 1
    
    raise ValueError(f"Could not find n=14 action for pair {pair_n13}")


def run_episode_smaller_n_with_n14_model(
    model: MLPQNetwork,
    env: SortingNetwork,
    n_env: int,
    device: str = "cuda",
    max_steps: int = 100,
    verbose: bool = True,
    epsilon: float = 0.0
) -> Tuple[List[Tuple[int, int]], float, bool, int]:
    """
    Run a single episode on smaller n environment using n=14 model.
    """
    state, _ = env.reset()
    actions_taken = []
    total_reward = 0
    done = False
    
    # Get environment action pairs
    env_action_pairs = env.action_pairs
    
    for step in range(max_steps):
        # Get current state and length
        state_np = state.cpu().numpy() if isinstance(state, torch.Tensor) else state
        state_length = len(state_np)
        
        # Prepare state for n=14 model (needs to be on correct device)
        state_t = torch.from_numpy(state_np).long().to(device)
        if state_t.dim() == 1:
            state_t = state_t.unsqueeze(0)
        lengths_t = torch.tensor([state_length], device=device, dtype=torch.long)
        
        # Get Q-values from n=14 model
        with torch.no_grad():
            q_values = model(state_t, lengths_t)  # [1, 91] for n=14
        
        q_values_np = q_values[0].cpu().numpy()  # [91]
        
        # We need to mask out actions that involve wires >= n_env
        # Valid actions for n_env are pairs (i,j) where both i,j < n_env
        valid_mask = np.zeros(91, dtype=bool)
        action_idx_n14 = 0
        for i in range(14):
            for j in range(i + 1, 14):
                if i < n_env and j < n_env:
                    valid_mask[action_idx_n14] = True
                action_idx_n14 += 1
        
        # Mask invalid actions with -inf
        q_values_masked = q_values_np.copy()
        q_values_masked[~valid_mask] = -np.inf
        
        # Epsilon-greedy action selection
        if epsilon > 0 and np.random.random() < epsilon:
            # Random action from valid actions
            valid_indices = np.where(valid_mask)[0]
            action_n14 = int(np.random.choice(valid_indices))
        else:
            # Select best valid action in n=14 space
            action_n14 = int(np.argmax(q_values_masked))
        
        # Convert to n=13 action index
        # Find which pair this corresponds to
        temp_idx = 0
        selected_pair = None
        for i in range(14):
            for j in range(i + 1, 14):
                if temp_idx == action_n14:
                    selected_pair = (i, j)
                    break
                temp_idx += 1
            if selected_pair:
                break
        
        # Find this pair in environment action space
        try:
            action_env = env_action_pairs.index(selected_pair)
        except ValueError:
            print(f"Error: selected pair {selected_pair} not in n={n_env} action space")
            break
        
        # Take step in environment
        next_state, reward, done = env.step(action_env)
        action_pair = selected_pair
        actions_taken.append(action_pair)
        total_reward += reward
        
        if verbose and step < 20:
            print(f"Step {step+1}: Action ({action_pair[0]:2d}, {action_pair[1]:2d}), "
                  f"Q={q_values_np[action_n14]:.4f}, Reward={reward:.2f}")
        
        state = next_state
        
        if done:
            break
    
    return actions_taken, total_reward, done, len(actions_taken)


def main():
    parser = argparse.ArgumentParser(description="Test n=14 model on smaller environments (n=4..13)")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to n=14 checkpoint"
    )
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=10,
        help="Number of episodes to run per n"
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=100,
        help="Max steps per episode"
    )
    parser.add_argument(
        "--min_n",
        type=int,
        default=4,
        help="Minimum n to test"
    )
    parser.add_argument(
        "--max_n",
        type=int,
        default=13,
        help="Maximum n to test"
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON path for results"
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device (cuda/cpu)"
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.0,
        help="Epsilon for epsilon-greedy exploration (0.0 = greedy only)"
    )
    parser.add_argument(
        "--epsilon_for_n",
        type=str,
        default=None,
        help="Comma-separated list of n values to apply epsilon to (e.g., '6,10')"
    )
    args = parser.parse_args()
    
    device = args.device if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}\n")
    
    # Load n=14 model
    model, ckpt = load_n14_model(args.checkpoint, device)
    
    # Known optimal values
    known_optimal = {4: 5, 5: 9, 6: 12, 7: 16, 8: 19, 9: 25, 10: 29, 11: 35, 12: 39, 13: 45, 14: 51}
    
    # Parse epsilon_for_n
    epsilon_for_n_set = set()
    if args.epsilon_for_n:
        epsilon_for_n_set = set(int(x.strip()) for x in args.epsilon_for_n.split(','))
        print(f"Using epsilon={args.epsilon} for n in {epsilon_for_n_set}")
    
    # Results across all n
    all_results = {}
    
    # Test each n from min_n to max_n
    for n in range(args.min_n, args.max_n + 1):
        print(f"\n{'='*70}")
        print(f"Testing n={n}")
        print(f"{'='*70}")
        
        # Determine epsilon for this n
        use_epsilon = args.epsilon if n in epsilon_for_n_set else 0.0
        
        # Run episodes
        print(f"\nRunning {args.num_episodes} episodes (epsilon={use_epsilon})...")
        
        results = []
        successes = 0
        lengths = []
        
        for ep in range(args.num_episodes):
            # Create fresh environment for each episode to avoid state pollution
            env = SortingNetwork(visible_n=n)
            if ep == 0:
                print(f"n={n} action space: {env.num_actions} (C({n},2)={math.comb(n,2)})")
                print(f"Known optimal: {known_optimal.get(n, 'unknown')}")
            
            actions, reward, done, num_actions = run_episode_smaller_n_with_n14_model(
                model, env, n, device, args.max_steps, verbose=False, epsilon=use_epsilon
            )
            
            results.append({
                "episode": ep + 1,
                "actions": actions,
                "num_actions": num_actions,
                "reward": reward,
                "success": done
            })
            
            status = "✅" if done else "❌"
            print(f"  {status} Episode {ep+1}: {num_actions} comparators, success={done}")
            
            if done:
                successes += 1
                lengths.append(num_actions)
        
        # Summary for this n
        print(f"\nSummary for n={n}:")
        print(f"  Success rate: {successes}/{args.num_episodes} ({100*successes/args.num_episodes:.1f}%)")
        
        summary_n = {
            "n": n,
            "known_optimal": known_optimal.get(n),
            "num_episodes": args.num_episodes,
            "success_rate": successes / args.num_episodes,
            "successes": successes,
            "episodes": results
        }
        
        if lengths:
            print(f"  Best: {min(lengths)} comparators")
            print(f"  Worst: {max(lengths)} comparators")
            print(f"  Mean: {np.mean(lengths):.2f}")
            print(f"  Std: {np.std(lengths):.2f}")
            
            summary_n["successful_lengths"] = {
                "min": int(min(lengths)),
                "max": int(max(lengths)),
                "mean": float(np.mean(lengths)),
                "std": float(np.std(lengths))
            }
        
        all_results[f"n{n}"] = summary_n
    
    # Overall summary
    print(f"\n{'='*70}")
    print("OVERALL SUMMARY")
    print(f"{'='*70}")
    print(f"{'n':<4} {'Optimal':<8} {'Episodes':<10} {'Success':<10} {'Best':<8} {'Mean':<8}")
    print("-" * 70)
    
    for n in range(args.min_n, args.max_n + 1):
        summary = all_results[f"n{n}"]
        optimal = summary['known_optimal'] or '?'
        success = f"{summary['successes']}/{summary['num_episodes']}"
        
        if 'successful_lengths' in summary:
            best = summary['successful_lengths']['min']
            mean = f"{summary['successful_lengths']['mean']:.1f}"
        else:
            best = "-"
            mean = "-"
        
        print(f"{n:<4} {optimal:<8} {args.num_episodes:<10} {success:<10} {best:<8} {mean:<8}")
    
    # Save results
    if args.output:
        output_path = Path(args.output).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        final_output = {
            "checkpoint": str(args.checkpoint),
            "model_n": 14,
            "test_range": {"min_n": args.min_n, "max_n": args.max_n},
            "num_episodes_per_n": args.num_episodes,
            "results": all_results
        }
        
        with output_path.open("w") as f:
            json.dump(final_output, f, indent=2)
        
        print(f"\nWrote: {output_path}")


if __name__ == "__main__":
    main()

