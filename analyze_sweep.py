#!/usr/bin/env python3
"""Analyze grid sweep results for n=14 hyperparameter tuning."""

import json
import os
import glob
from collections import defaultdict

def load_results():
    """Load all completed experiment results."""
    results = []
    result_files = glob.glob("sweep_n14/result_*.json")
    
    for result_file in result_files:
        try:
            with open(result_file, 'r') as f:
                results.append(json.load(f))
        except json.JSONDecodeError:
            continue  # Skip incomplete files
    
    return results

def print_summary(results):
    """Print summary of sweep results."""
    if not results:
        print("No results found yet. Experiments may still be running.")
        return
    
    # Total experiments
    total_expected = 216  # 3*3*3*2*2*2
    completed = len(results)
    
    print("="*80)
    print(f"GRID SWEEP PROGRESS: {completed}/{total_expected} experiments completed")
    print("="*80)
    print()
    
    # Sort by performance
    valid_results = [r for r in results if r['final_best'] != float('inf')]
    invalid_results = [r for r in results if r['final_best'] == float('inf')]
    
    if valid_results:
        valid_results.sort(key=lambda x: (x['final_best'], -x['avg_reward_last100']))
        
        print(f"Valid solutions found: {len(valid_results)}/{completed}")
        print(f"No solution found: {len(invalid_results)}/{completed}")
        print()
        
        # Top 20 configurations
        print("="*80)
        print("TOP 20 CONFIGURATIONS (by best_found, then avg_reward)")
        print("="*80)
        print()
        
        for i, res in enumerate(valid_results[:20]):
            cfg = res['config']
            print(f"{i+1}. Exp {res['exp_id']:3d}: best={res['final_best']:3.0f} (gap={res['gap_from_optimal']:+.1f}) "
                  f"│ reward={res['avg_reward_last100']:+6.2f} │ loss={res['avg_loss_last100']:6.4f} │ Q={res['avg_q_last100']:6.2f}")
            print(f"   lr={cfg['lr']:.0e} │ arch={cfg['layer_size']}x{cfg['num_layers']} │ "
                  f"bs={cfg['batch_size']} │ ε_end={cfg['end_epsilon']:.3f} │ γ={cfg['gamma']:.2f}")
            print()
    else:
        print("No valid solutions found yet.")
        print()
    
    # Analyze hyperparameter importance
    if len(valid_results) >= 10:
        print("="*80)
        print("HYPERPARAMETER ANALYSIS")
        print("="*80)
        print()
        
        # Group by each hyperparameter
        param_stats = defaultdict(lambda: defaultdict(list))
        
        for res in valid_results:
            cfg = res['config']
            for param in ['lr', 'layer_size', 'num_layers', 'batch_size', 'end_epsilon', 'gamma']:
                value = cfg[param]
                param_stats[param][value].append(res['final_best'])
        
        # Print statistics for each parameter
        for param in ['lr', 'layer_size', 'num_layers', 'batch_size', 'end_epsilon', 'gamma']:
            print(f"\n{param.upper()}:")
            values_stats = param_stats[param]
            
            # Sort by average performance
            sorted_values = sorted(values_stats.items(), 
                                  key=lambda x: sum(x[1])/len(x[1]))
            
            for value, bests in sorted_values:
                avg_best = sum(bests) / len(bests)
                min_best = min(bests)
                count = len(bests)
                print(f"  {value:>10}: avg_best={avg_best:5.1f}, min_best={min_best:3.0f}, n={count:3d}")
        
        print()
    
    # Training dynamics insights
    if len(valid_results) >= 5:
        print("="*80)
        print("TRAINING DYNAMICS")
        print("="*80)
        print()
        
        # Loss analysis
        avg_loss = sum(r['avg_loss_last100'] for r in valid_results) / len(valid_results)
        avg_q = sum(r['avg_q_last100'] for r in valid_results) / len(valid_results)
        avg_reward = sum(r['avg_reward_last100'] for r in valid_results) / len(valid_results)
        
        print(f"Average metrics (last 100 episodes) across {len(valid_results)} valid experiments:")
        print(f"  Loss:   {avg_loss:.4f}")
        print(f"  Q-value: {avg_q:.3f}")
        print(f"  Reward:  {avg_reward:.3f}")
        print()
        
        # Identify experiments with good learning dynamics
        good_learners = sorted(valid_results, 
                              key=lambda x: (x['final_best'], x['avg_loss_last100']))[:5]
        
        print("Best 5 experiments by (best_found, loss):")
        for i, res in enumerate(good_learners, 1):
            cfg = res['config']
            print(f"{i}. Exp {res['exp_id']}: best={res['final_best']}, "
                  f"loss={res['avg_loss_last100']:.4f}, "
                  f"Q={res['avg_q_last100']:.2f}, "
                  f"lr={cfg['lr']:.0e}")
    
    print()
    print("="*80)
    print(f"Analysis complete. Run again to see updated results.")
    print("="*80)

def main():
    results = load_results()
    print_summary(results)

if __name__ == "__main__":
    main()

