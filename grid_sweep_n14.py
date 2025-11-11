#!/usr/bin/env python3
"""Grid sweep for n=14 hyperparameter tuning - short experiments to find promising configs."""

import torch
import json
import os
import sys
import time
from itertools import product
from deepq_n import QNetwork, ReplayBuffer
from sorting_network_env import SortingNetwork
from trainer import train_dqn

def run_experiment(config, exp_id):
    """Run a single experiment with given hyperparameters."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    n = 14
    best_known = 50
    
    print("="*70)
    print(f"EXPERIMENT {exp_id}")
    print("="*70)
    print(f"Config: {json.dumps(config, indent=2)}")
    print()
    
    # Setup environment
    env = SortingNetwork(num_inputs=n, best_known=best_known, device=device, return_gpu_tensors=True)
    
    input_dim = env.observation_space.shape[0]
    output_dim = env.action_space.n
    
    # Create networks with config parameters
    qnet = QNetwork(input_dim, output_dim, 
                    layer_size=config['layer_size'], 
                    num_layers=config['num_layers']).to(device)
    target_qnet = QNetwork(input_dim, output_dim, 
                          layer_size=config['layer_size'], 
                          num_layers=config['num_layers']).to(device)
    target_qnet.load_state_dict(qnet.state_dict())
    
    total_params = sum(p.numel() for p in qnet.parameters())
    print(f"Q-Network: {total_params:,} parameters")
    print()
    
    # Run training
    start_time = time.time()
    rewards_history, losses_history, q_values_history = train_dqn(
        env, qnet, target_qnet,
        num_episodes=config['num_episodes'],
        max_steps_per_episode=config['max_steps'],
        batch_size=config['batch_size'],
        gamma=config['gamma'],
        lr=config['lr'],
        buffer_capacity=config['buffer_capacity'],
        start_epsilon=1.0,
        end_epsilon=config['end_epsilon'],
        epsilon_decay_steps=config['epsilon_decay_steps'],
        target_update_freq=config['target_update_freq'],
        learning_frequency=4,
        use_mixed_precision=True,
        device=device,
        save_freq=100000,  # Don't save checkpoints during sweep
        checkpoint_path=f"sweep_n14/exp_{exp_id}"
    )
    elapsed_time = time.time() - start_time
    
    # Compute metrics
    final_best = env.best_found
    gap = final_best - best_known if final_best != float('inf') else float('inf')
    
    # Average metrics over last portions
    avg_reward_last100 = sum(rewards_history[-100:]) / min(100, len(rewards_history)) if rewards_history else 0
    avg_loss_last100 = sum(losses_history[-100:]) / min(100, len(losses_history)) if losses_history else 0
    avg_q_last100 = sum(q_values_history[-100:]) / min(100, len(q_values_history)) if q_values_history else 0
    
    # Track progress over time
    avg_reward_first100 = sum(rewards_history[:100]) / min(100, len(rewards_history)) if rewards_history else 0
    avg_loss_first100 = sum(losses_history[:100]) / min(100, len(losses_history)) if losses_history else 0
    
    results = {
        'exp_id': exp_id,
        'config': config,
        'final_best': final_best,
        'gap_from_optimal': gap,
        'best_actions_length': len(env.best_actions) if env.best_actions else 0,
        'avg_reward_last100': avg_reward_last100,
        'avg_reward_first100': avg_reward_first100,
        'avg_loss_last100': avg_loss_last100,
        'avg_loss_first100': avg_loss_first100,
        'avg_q_last100': avg_q_last100,
        'elapsed_time': elapsed_time,
        'total_params': total_params,
    }
    
    print("\n" + "="*70)
    print(f"EXPERIMENT {exp_id} RESULTS")
    print("="*70)
    print(f"Best found: {final_best} comparators (gap: {gap})")
    print(f"Avg reward (last 100): {avg_reward_last100:.3f}")
    print(f"Avg loss (last 100): {avg_loss_last100:.4f}")
    print(f"Avg Q-value (last 100): {avg_q_last100:.3f}")
    print(f"Time: {elapsed_time:.1f}s")
    print("="*70)
    print()
    
    return results


def main():
    # Create output directory
    os.makedirs("sweep_n14", exist_ok=True)
    
    # Get experiment ID from command line (for parallel runs)
    if len(sys.argv) > 1:
        exp_id = int(sys.argv[1])
        run_single = True
    else:
        exp_id = None
        run_single = False
    
    # Define hyperparameter grid - SHORT experiments to identify promising configs
    grid = {
        'lr': [1e-4, 3e-4, 5e-4],  # Learning rate
        'layer_size': [512, 768, 1024],  # Network width
        'num_layers': [3, 4, 5],  # Network depth
        'batch_size': [256, 512],  # Batch size
        'end_epsilon': [0.02, 0.05],  # Final exploration rate
        'gamma': [0.98, 0.99],  # Discount factor
    }
    
    # Fixed parameters for SHORT experiments
    base_config = {
        'num_episodes': 2000,  # SHORT: only 2000 episodes instead of 30000
        'max_steps': 250,  # Don't cap too much - allow exploration
        'buffer_capacity': 100000,  # Smaller buffer for faster experiments
        'epsilon_decay_steps': 80000,  # Proportionally scaled down
        'target_update_freq': 1000,
    }
    
    # Generate all combinations
    param_names = list(grid.keys())
    param_values = list(grid.values())
    all_configs = []
    
    for values in product(*param_values):
        config = base_config.copy()
        for name, value in zip(param_names, values):
            config[name] = value
        all_configs.append(config)
    
    print(f"Total experiments in grid: {len(all_configs)}")
    print(f"Each experiment: {base_config['num_episodes']} episodes")
    print()
    
    if run_single:
        # Run single experiment (for parallel execution)
        if exp_id >= len(all_configs):
            print(f"Error: Experiment ID {exp_id} out of range (0-{len(all_configs)-1})")
            sys.exit(1)
        
        config = all_configs[exp_id]
        results = run_experiment(config, exp_id)
        
        # Save individual result
        result_file = f"sweep_n14/result_{exp_id}.json"
        with open(result_file, 'w') as f:
            json.dump(results, f, indent=2)
        print(f"Results saved to {result_file}")
    else:
        # Run all experiments sequentially
        all_results = []
        for i, config in enumerate(all_configs):
            results = run_experiment(config, i)
            all_results.append(results)
            
            # Save individual result
            result_file = f"sweep_n14/result_{i}.json"
            with open(result_file, 'w') as f:
                json.dump(results, f, indent=2)
        
        # Save combined results
        summary_file = "sweep_n14/all_results.json"
        with open(summary_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        # Print summary sorted by performance
        print("\n" + "="*70)
        print("GRID SWEEP SUMMARY - Top 10 Configurations")
        print("="*70)
        all_results.sort(key=lambda x: (x['final_best'], -x['avg_reward_last100']))
        
        for i, res in enumerate(all_results[:10]):
            print(f"\n{i+1}. Exp {res['exp_id']}: Best={res['final_best']} (gap={res['gap_from_optimal']:.1f})")
            cfg = res['config']
            print(f"   lr={cfg['lr']}, size={cfg['layer_size']}x{cfg['num_layers']}, "
                  f"bs={cfg['batch_size']}, eps_end={cfg['end_epsilon']}, gamma={cfg['gamma']}")
            print(f"   Avg reward: {res['avg_reward_last100']:.3f}, "
                  f"Avg loss: {res['avg_loss_last100']:.4f}, Avg Q: {res['avg_q_last100']:.3f}")
        
        print(f"\n\nFull results saved to {summary_file}")


if __name__ == "__main__":
    main()

