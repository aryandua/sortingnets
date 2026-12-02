#!/usr/bin/env python3
"""Run grid sweep experiments in parallel using multiprocessing."""

import sys
import os
import json
import multiprocessing as mp
from itertools import product
import torch
from grid_sweep_n14 import run_experiment

def worker(exp_id, config, queue):
    """Worker function to run a single experiment."""
    try:
        # Set different random seeds for different workers
        torch.manual_seed(exp_id)
        
        result = run_experiment(config, exp_id)
        
        # Save individual result
        os.makedirs("sweep_n14", exist_ok=True)
        result_file = f"sweep_n14/result_{exp_id}.json"
        with open(result_file, 'w') as f:
            json.dump(result, f, indent=2)
        
        queue.put(('success', exp_id, result))
    except Exception as e:
        queue.put(('error', exp_id, str(e)))

def main():
    num_workers = int(sys.argv[1]) if len(sys.argv) > 1 else 4
    
    print(f"Starting parallel grid sweep with {num_workers} workers")
    print()
    
    # Define hyperparameter grid (same as in grid_sweep_n14.py)
    grid = {
        'lr': [1e-4, 3e-4, 5e-4],
        'layer_size': [512, 768, 1024],
        'num_layers': [3, 4, 5],
        'batch_size': [256, 512],
        'end_epsilon': [0.02, 0.05],
        'gamma': [0.98, 0.99],
    }
    
    base_config = {
        'num_episodes': 2000,
        'max_steps': 250,
        'buffer_capacity': 100000,
        'epsilon_decay_steps': 80000,
        'target_update_freq': 1000,
    }
    
    # Generate all configurations
    param_names = list(grid.keys())
    param_values = list(grid.values())
    all_configs = []
    
    for values in product(*param_values):
        config = base_config.copy()
        for name, value in zip(param_names, values):
            config[name] = value
        all_configs.append(config)
    
    total_experiments = len(all_configs)
    print(f"Total experiments: {total_experiments}")
    print()
    
    # Check which experiments are already done
    completed = set()
    for i in range(total_experiments):
        result_file = f"sweep_n14/result_{i}.json"
        if os.path.exists(result_file):
            try:
                with open(result_file, 'r') as f:
                    json.load(f)  # Verify it's valid JSON
                completed.add(i)
            except:
                pass
    
    remaining = [i for i in range(total_experiments) if i not in completed]
    
    print(f"Already completed: {len(completed)}/{total_experiments}")
    print(f"Remaining: {len(remaining)}/{total_experiments}")
    print()
    
    if not remaining:
        print("All experiments already completed!")
        return
    
    # Use multiprocessing with spawn method for CUDA compatibility
    mp.set_start_method('spawn', force=True)
    
    # Create process pool
    manager = mp.Manager()
    result_queue = manager.Queue()
    
    completed_count = len(completed)
    
    # Process experiments in batches
    for batch_start in range(0, len(remaining), num_workers):
        batch = remaining[batch_start:batch_start + num_workers]
        
        print(f"Starting batch: experiments {batch}")
        
        processes = []
        for exp_id in batch:
            config = all_configs[exp_id]
            p = mp.Process(target=worker, args=(exp_id, config, result_queue))
            p.start()
            processes.append((exp_id, p))
        
        # Wait for all processes in batch to complete
        for exp_id, p in processes:
            p.join()
            completed_count += 1
            print(f"Progress: {completed_count}/{total_experiments} experiments completed")
        
        # Collect results from queue
        while not result_queue.empty():
            status, exp_id, data = result_queue.get()
            if status == 'error':
                print(f"ERROR in experiment {exp_id}: {data}")
            else:
                best = data.get('final_best', float('inf'))
                gap = data.get('gap_from_optimal', float('inf'))
                print(f"Exp {exp_id}: best={best}, gap={gap}")
        
        print()
    
    print("="*70)
    print("GRID SWEEP COMPLETED!")
    print("="*70)
    print(f"Total experiments: {total_experiments}")
    print()
    print("Run 'python3 analyze_sweep.py' to see detailed results")

if __name__ == "__main__":
    main()

