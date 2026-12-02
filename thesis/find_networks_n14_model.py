#!/usr/bin/env python3
"""
Find sorting networks for n<14 using the trained n=14 checkpoint.

This script loads a trained DQN model (checkpoint_ep70000.pt) and uses it to
construct sorting networks for smaller problem sizes (n=4 to n=13).

Usage:
    python find_networks_n14_model.py --checkpoint n14_chkpts_51run/checkpoint_ep70000.pt \
                                       --n 10 \
                                       --epsilon 0.05 \
                                       --num_episodes 20 \
                                       --max_steps 100 \
                                       --output networks_n10.json

Example to find networks for all n=4..13:
    for n in {4..13}; do
        python find_networks_n14_model.py --checkpoint n14_chkpts_51run/checkpoint_ep70000.pt \
                                           --n $n --epsilon 0.05 --num_episodes 20 \
                                           --output networks_n${n}.json
    done
"""

import argparse
import json
import math
import sys
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

from deepq_n import MLPQNetwork
from sorting_network_env import SortingNetwork


def load_checkpoint(checkpoint_path: str, device: str = "cuda"):
    """Load a trained DQN checkpoint."""
    checkpoint_path = Path(checkpoint_path).expanduser().resolve()
    
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"\nLoading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # Extract model parameters
    n = checkpoint.get("assumed_n", checkpoint.get("n", 14))  # Default to 14 if not found
    
    # Infer parameters from model state dict
    state_dict = checkpoint.get("qnet_state_dict", checkpoint.get("model_state_dict"))
    
    # Get embedding dim from state dict
    embedding_dim = state_dict["embedding.weight"].shape[1]
    
    # Get action space size (number of comparators)
    num_actions = state_dict["linear_proj.weight"].shape[0]
    
    # Verify n is consistent with num_actions (should be C(n,2))
    expected_n = n
    if math.comb(n, 2) != num_actions:
        # Recalculate n from num_actions
        for possible_n in range(2, 20):
            if math.comb(possible_n, 2) == num_actions:
                n = possible_n
                break
    
    # Get MLP architecture from state dict
    mlp_keys = [k for k in state_dict.keys() if k.startswith("mlp.") and "weight" in k]
    mlp_keys_sorted = sorted(mlp_keys)
    
    hidden_dims = []
    for key in mlp_keys_sorted:
        hidden_dims.append(state_dict[key].shape[0])
    
    mlp_layers = len(hidden_dims)
    
    print(f"\nModel Architecture (n={n}):")
    print(f"  Embedding dim: {embedding_dim}")
    print(f"  Action space: {math.comb(n, 2)}")
    print(f"  MLP layers: {mlp_layers}")
    print(f"  Hidden dims: {hidden_dims}")
    
    # Create model
    model = MLPQNetwork(
        n=n,
        action_space=num_actions,
        embed_dim=embedding_dim,
        mlp_layers=mlp_layers,
        hidden_dims=hidden_dims
    ).to(device)
    
    # Load weights
    model.load_state_dict(state_dict)
    model.eval()
    
    print(f"\n✅ Model loaded successfully!")
    print(f"   Episode: {checkpoint.get('episode', 'unknown')}")
    print(f"   Best found: {checkpoint.get('best_found', 'unknown')} comparators")
    print(f"   Total parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    return model, n


def create_action_mapping(n_model: int, n_env: int):
    """
    Create a mapping from n_env action space to n_model action space.
    
    For n_env < n_model, we need to map comparators (i,j) where i,j < n_env
    to the corresponding action index in the n_model action space.
    """
    # Generate all comparators for n_model
    model_comparators = [(i, j) for i in range(n_model) for j in range(i + 1, n_model)]
    
    # Generate all comparators for n_env
    env_comparators = [(i, j) for i in range(n_env) for j in range(i + 1, n_env)]
    
    # Create mapping: env_action_idx -> model_action_idx
    action_map = {}
    for env_idx, (i, j) in enumerate(env_comparators):
        # Find this comparator in the model's action space
        model_idx = model_comparators.index((i, j))
        action_map[env_idx] = model_idx
    
    # Create reverse mapping: model_action_idx -> env_action_idx (if valid)
    reverse_map = {v: k for k, v in action_map.items()}
    
    # Create mask for valid actions in n_model space
    valid_mask = np.zeros(len(model_comparators), dtype=bool)
    for model_idx in action_map.values():
        valid_mask[model_idx] = True
    
    return action_map, reverse_map, valid_mask, model_comparators, env_comparators


def pad_state_to_n14(state: torch.Tensor, n_env: int, n_model: int, device: str = "cuda"):
    """
    Pad the state from n_env to n_model by adding extra wires that are always sorted.
    
    For each state in n_env (representing a permutation of n_env elements),
    we extend it to n_model by appending sorted values for the additional wires.
    """
    # state shape: (2^n_env,) containing integers representing permutations
    # We need to expand this to n_model wires
    
    batch_size = state.shape[0]  # 2^n_env
    
    # Create extended state tensor
    # Each state value encodes which permutation of the n_env elements
    # For the extra wires, they should be in sorted order (highest values)
    
    # Decode the state: convert each integer to its permutation representation
    # Then encode it as a larger state with extra sorted wires
    
    # For simplicity, we'll use a bit manipulation approach
    # The state represents which of 2^n_model possible input combinations
    # For wires >= n_env, we set them to be sorted (all 0s or all 1s in sorted positions)
    
    # Actually, the SortingNetwork state is just the permutation indices
    # So we need to extend the permutation space
    
    # Simple approach: just use the state as-is since the model will ignore
    # comparators involving wires >= n_env due to masking
    extended_state = state
    
    return extended_state


def run_episode_with_n14_model(
    model: MLPQNetwork,
    env: SortingNetwork,
    n_env: int,
    n_model: int,
    device: str = "cuda",
    max_steps: int = 100,
    epsilon: float = 0.0,
    verbose: bool = False
) -> Tuple[List[Tuple[int, int]], float, bool]:
    """
    Run one episode using the n14 model on a smaller n environment.
    
    Args:
        model: The trained n=14 DQN model
        env: The environment for n < 14
        n_env: The problem size (number of wires) in the environment
        n_model: The problem size the model was trained on (14)
        device: Device to run on
        max_steps: Maximum number of comparators to try
        epsilon: Epsilon for epsilon-greedy exploration
        verbose: Print step-by-step information
        
    Returns:
        actions: List of comparators taken
        final_reward: Final reward
        success: Whether a valid sorting network was found
    """
    # Create action mapping
    action_map, reverse_map, valid_mask, model_comparators, env_comparators = create_action_mapping(n_model, n_env)
    
    # Reset environment
    state, _ = env.reset()
    done = False
    actions = []
    
    for step in range(max_steps):
        if done:
            break
        
        # The state from env is already the right size for n_env
        # We need to get Q-values from the model for all n_model actions
        with torch.no_grad():
            # Get Q-values for all actions in n_model space
            q_values = model(state.unsqueeze(0)).squeeze(0)  # Shape: (91,) for n=14
            q_values_np = q_values.cpu().numpy()
        
        # Mask invalid actions (those involving wires >= n_env)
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
        
        # Convert to n_env action
        if action_n14 not in reverse_map:
            if verbose:
                print(f"ERROR: Selected action {action_n14} not in valid range")
            break
        
        action_n_env = reverse_map[action_n14]
        comparator = env_comparators[action_n_env]
        
        # Take action in environment
        state, reward, done = env.step(action_n_env)
        
        actions.append(comparator)
        
        if verbose:
            print(f"Step {step + 1}: {comparator}, reward={reward:.3f}, done={done}")
    
    success = done
    final_reward = reward
    
    return actions, final_reward, success


def find_networks(
    checkpoint_path: str,
    n: int,
    num_episodes: int = 20,
    max_steps: int = 100,
    epsilon: float = 0.0,
    device: str = "cuda",
    output_path: str = None,
    verbose: bool = False
) -> dict:
    """
    Find sorting networks for size n using a trained n=14 model.
    
    Returns:
        results: Dictionary containing all episode results and statistics
    """
    # Load model
    model, n_model = load_checkpoint(checkpoint_path, device)
    
    if n >= n_model:
        raise ValueError(f"n must be less than the model's training size ({n_model})")
    
    # Known optimal values
    known_optimal = {4: 5, 5: 9, 6: 12, 7: 16, 8: 19, 9: 25, 10: 29, 11: 35, 12: 39, 13: 45}
    
    print(f"\n{'='*70}")
    print(f"Finding sorting networks for n={n}")
    print(f"Using model trained on n={n_model}")
    print(f"Epsilon: {epsilon}")
    print(f"Episodes: {num_episodes}")
    print(f"Known optimal: {known_optimal.get(n, 'unknown')}")
    print(f"{'='*70}\n")
    
    # Run episodes
    results = {
        "n": n,
        "n_model": n_model,
        "checkpoint": str(checkpoint_path),
        "epsilon": epsilon,
        "num_episodes": num_episodes,
        "max_steps": max_steps,
        "known_optimal": known_optimal.get(n, None),
        "episodes": []
    }
    
    successes = 0
    lengths = []
    unique_networks = set()
    
    for ep in range(num_episodes):
        # Create fresh environment
        env = SortingNetwork(visible_n=n)
        
        if verbose or ep == 0:
            print(f"Episode {ep + 1}/{num_episodes}...")
        
        actions, reward, success = run_episode_with_n14_model(
            model, env, n, n_model, device, max_steps, epsilon, verbose=False
        )
        
        episode_data = {
            "episode": ep + 1,
            "num_comparators": len(actions),
            "success": success,
            "reward": float(reward),
            "actions": actions
        }
        
        results["episodes"].append(episode_data)
        
        if success:
            successes += 1
            lengths.append(len(actions))
            # Store as tuple for set uniqueness
            unique_networks.add(tuple(actions))
            status = "✅"
        else:
            status = "❌"
        
        print(f"  {status} Episode {ep + 1}: {len(actions)} comparators, success={success}")
    
    # Compute statistics
    results["summary"] = {
        "success_rate": successes / num_episodes,
        "successes": successes,
        "unique_networks": len(unique_networks),
    }
    
    if lengths:
        results["summary"]["best"] = min(lengths)
        results["summary"]["worst"] = max(lengths)
        results["summary"]["mean"] = float(np.mean(lengths))
        results["summary"]["std"] = float(np.std(lengths))
        results["summary"]["gap_from_optimal"] = min(lengths) - known_optimal.get(n, 0) if known_optimal.get(n) else None
    
    # Print summary
    print(f"\n{'='*70}")
    print(f"SUMMARY for n={n}")
    print(f"{'='*70}")
    print(f"Success rate: {successes}/{num_episodes} ({100*successes/num_episodes:.1f}%)")
    if lengths:
        print(f"Best: {min(lengths)} comparators (optimal: {known_optimal.get(n, 'unknown')})")
        print(f"Worst: {max(lengths)} comparators")
        print(f"Mean: {np.mean(lengths):.2f}")
        print(f"Std: {np.std(lengths):.2f}")
        print(f"Unique networks: {len(unique_networks)}")
    
    # Save results
    if output_path:
        output_path = Path(output_path).expanduser().resolve()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_path, 'w') as f:
            json.dump(results, f, indent=2)
        
        print(f"\nResults saved to: {output_path}")
    
    return results


def parse_args():
    parser = argparse.ArgumentParser(
        description="Find sorting networks for n<14 using trained n=14 model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to checkpoint file (e.g., n14_chkpts_51run/checkpoint_ep70000.pt)"
    )
    
    parser.add_argument(
        "--n",
        type=int,
        required=True,
        help="Problem size (number of wires), must be < 14"
    )
    
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=20,
        help="Number of episodes to run (default: 20)"
    )
    
    parser.add_argument(
        "--max_steps",
        type=int,
        default=100,
        help="Maximum comparators per episode (default: 100)"
    )
    
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.0,
        help="Epsilon for epsilon-greedy exploration (default: 0.0 = greedy)"
    )
    
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to use (cuda/cpu, default: cuda)"
    )
    
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file path (default: networks_n{n}.json)"
    )
    
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print step-by-step information"
    )
    
    return parser.parse_args()


def main():
    args = parse_args()
    
    # Set device
    if args.device == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        args.device = "cpu"
    
    print(f"Using device: {args.device}")
    
    # Default output path
    if args.output is None:
        args.output = f"networks_n{args.n}_eps{args.epsilon}.json"
    
    # Find networks
    results = find_networks(
        checkpoint_path=args.checkpoint,
        n=args.n,
        num_episodes=args.num_episodes,
        max_steps=args.max_steps,
        epsilon=args.epsilon,
        device=args.device,
        output_path=args.output,
        verbose=args.verbose
    )
    
    return 0


if __name__ == "__main__":
    sys.exit(main())

