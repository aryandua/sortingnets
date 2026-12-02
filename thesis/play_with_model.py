#!/usr/bin/env python3
"""Interactive script to play with a trained MLPQNetwork model for sorting networks."""

from typing import List, Tuple
import torch
import numpy as np
from deepq_n import MLPQNetwork
from sorting_network_env import SortingNetwork
from visualize_network import visualize_network_ascii, visualize_network_matplotlib


class ModelPlayer:
    """Class to interact with a trained sorting network model."""
    
    def __init__(self, checkpoint_path, device=None):
        """Load a trained model from checkpoint.
        
        Args:
            checkpoint_path: Path to the .pt checkpoint file
            device: Device to run on ('cuda' or 'cpu'). Auto-detects if None.
        """
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load checkpoint
        print(f"\nLoading checkpoint: {checkpoint_path}")
        ckpt = torch.load(checkpoint_path, map_location=self.device)
        
        # Extract checkpoint info
        self.n = ckpt.get('assumed_n', 14)
        self.best_found = ckpt.get('best_found', float('inf'))
        self.best_actions = ckpt.get('best_actions', [])
        self.episode = ckpt.get('episode', 'unknown')
        self.epsilon = ckpt.get('epsilon', 'unknown')
        
        print(f"\nCheckpoint Info:")
        print(f"  Episode: {self.episode}")
        print(f"  n: {self.n}")
        print(f"  Best found: {self.best_found} comparators")
        print(f"  Epsilon: {self.epsilon}")
        print(f"  Best actions: {len(self.best_actions)} comparators")
        
        # Infer model architecture from state dict
        sd = ckpt['qnet_state_dict']
        embed_dim = sd['embedding.weight'].shape[1]
        action_space = sd['linear_proj.weight'].shape[0]
        
        # Count MLP layers by looking at mlp.N.weight keys
        mlp_layer_indices = [int(k.split('.')[1]) for k in sd.keys() 
                             if k.startswith('mlp.') and '.weight' in k]
        if mlp_layer_indices:
            num_mlp_layers = len(mlp_layer_indices)
            hidden_dims = [sd[f'mlp.{i}.weight'].shape[0] for i in mlp_layer_indices]
        else:
            num_mlp_layers = 0
            hidden_dims = []
        
        print(f"\nModel Architecture:")
        print(f"  Embedding dim: {embed_dim}")
        print(f"  Action space: {action_space}")
        print(f"  MLP layers: {num_mlp_layers}")
        print(f"  Hidden dims: {hidden_dims}")
        
        # Create the model
        self.model = MLPQNetwork(
            n=self.n,
            action_space=action_space,
            embed_dim=embed_dim,
            mlp_layers=num_mlp_layers,
            hidden_dims=hidden_dims if hidden_dims else None
        ).to(self.device)
        
        # Load the trained weights
        self.model.load_state_dict(sd)
        self.model.eval()
        
        # Create environment for testing
        self.env = SortingNetwork(visible_n=self.n)
        
        print(f"\n✅ Model loaded successfully!")
        print(f"   Total parameters: {sum(p.numel() for p in self.model.parameters()):,}")
    
    def get_q_values(self, state, lengths=None):
        """Get Q-values for a given state.
        
        Args:
            state: State tensor (can be numpy array or torch tensor)
            lengths: Optional length of valid states
            
        Returns:
            Q-values for all actions
        """
        if isinstance(state, np.ndarray):
            state = torch.from_numpy(state).long()
        
        if state.device != self.device:
            state = state.to(self.device)
        
        with torch.no_grad():
            q_values = self.model(state, lengths)
        
        return q_values.cpu().numpy()

    def given_start_actions(self, actions: List[Tuple[int, int]]):
        """ Given a list of actions, first apply them, then use the policy to complete the sorting"""

        actions_taken = []
        total_reward = 0
        done = False
        state, _ = self.env.reset()
        
        # Apply the given starting actions
        for action_pair in actions:
            # Find the action index for this action pair
            action_idx = self.env.action_pairs.index(action_pair)
            next_state, reward, done = self.env.step(action_idx)
            actions_taken.append(action_pair)
            total_reward += reward
            state = next_state
            
            if done:
                return actions_taken, total_reward, done


        curr_step_num = 0
        
        # Continue with policy to complete the sorting
        while not done:
            curr_step_num += 1
            # Get current state length
            state_np = state.cpu().numpy() if isinstance(state, torch.Tensor) else state
            state_length = len(state_np)
            
            action = self.select_greedy_action(state, torch.tensor([state_length]))
            
            # Take step
            next_state, reward, done = self.env.step(action)
            action_pair = self.env.action_pairs[action]
            actions_taken.append(action_pair)
            total_reward += reward
            state = next_state

            if curr_step_num >= 200:
                return actions_taken, -10000, False

        return actions_taken, total_reward, done

        
    
    def select_greedy_action(self, state, lengths=None):
        """Select the best action according to the model.
        
        Args:
            state: Current state
            lengths: Optional state lengths
            
        Returns:
            Best action index
        """
        q_values = self.get_q_values(state, lengths)
        return int(np.argmax(q_values))

    def select_softmax_action(self, state, lengths=None):
        """Selects based on the softmax of the q values.
        
        Args:
            state: Current state
            lengths: Optional state lengths
        """
        q_values = self.get_q_values(state, lengths)
        softmax_q_values = np.exp(q_values) / np.sum(np.exp(q_values))
        action = np.random.choice(len(softmax_q_values.flatten()), p=softmax_q_values.flatten())
        return action
    
    def run_episode(self, max_steps=200, greedy=True, epsilon=0.25, verbose=True):
        """Run a full episode using the learned policy.
        
        Args:
            max_steps: Maximum number of steps
            greedy: If True, always pick best action. If False, use epsilon-greedy
            epsilon: Exploration rate (only used if greedy=False)
            verbose: Print detailed step information
            
        Returns:
            actions_taken: List of (i, j) action pairs
            total_reward: Total reward accumulated
            success: Whether the sorting was completed
        """
        state, _ = self.env.reset()
        actions_taken = []
        total_reward = 0
        done = False
        
        if verbose:
            print(f"\n{'='*70}")
            print(f"Running episode (max_steps={max_steps}, greedy={greedy}, epsilon={epsilon})")
            print(f"{'='*70}\n")
        
        for step in range(max_steps):
            # Get current state length
            state_np = state.cpu().numpy() if isinstance(state, torch.Tensor) else state
            state_length = len(state_np)
            
            # Select action
            if greedy or (np.random.random() > epsilon):
                action = self.select_greedy_action(state, torch.tensor([state_length]))
            else:
                action = self.env.action_space.sample()
            
            # Take step
            next_state, reward, done = self.env.step(action)
            action_pair = self.env.action_pairs[action]
            actions_taken.append(action_pair)
            total_reward += reward
            
            if verbose:
                q_vals = self.get_q_values(state, torch.tensor([state_length]))
                print(f"Step {step+1}: Action {action} -> Compare({action_pair[0]}, {action_pair[1]})")
                print(f"  State size: {state_length} -> {len(next_state.cpu().numpy())}")
                print(f"  Q-value: {q_vals[0, action]:.4f}")
                print(f"  Reward: {reward:.4f}, Total: {total_reward:.4f}")
            
            state = next_state
            
            if done:
                if verbose:
                    print(f"\n{'='*70}")
                    print(f"✅ DONE! Sorting completed in {len(actions_taken)} comparators")
                    print(f"{'='*70}")
                break
        
        if not done and verbose:
            print(f"\n{'='*70}")
            print(f"❌ Episode ended without completing sort (reached max_steps)")
            print(f"{'='*70}")
        
        return actions_taken, total_reward, done
    
    def test_multiple_episodes(self, num_episodes=10, max_steps=200, greedy=True):
        """Run multiple episodes and report statistics.
        
        Args:
            num_episodes: Number of episodes to run
            max_steps: Maximum steps per episode
            greedy: Whether to use greedy policy
            
        Returns:
            Statistics dictionary
        """
        print(f"\n{'='*70}")
        print(f"Testing {num_episodes} episodes")
        print(f"{'='*70}\n")
        
        results = []
        successes = 0
        
        for ep in range(num_episodes):
            actions, reward, done = self.run_episode(
                max_steps=max_steps,
                greedy=greedy,
                verbose=False
            )
            
            results.append({
                'episode': ep + 1,
                'num_actions': len(actions),
                'reward': reward,
                'success': done
            })
            
            if done:
                successes += 1
                status = "✅"
            else:
                status = "❌"
            
            print(f"{status} Episode {ep+1}: {len(actions)} comparators, reward={reward:.2f}")
        
        # Compute statistics
        success_rate = successes / num_episodes
        successful_results = [r for r in results if r['success']]
        
        print(f"\n{'='*70}")
        print(f"Summary:")
        print(f"  Success rate: {success_rate*100:.1f}% ({successes}/{num_episodes})")
        
        if successful_results:
            lengths = [r['num_actions'] for r in successful_results]
            print(f"  Successful episodes:")
            print(f"    Best: {min(lengths)} comparators")
            print(f"    Worst: {max(lengths)} comparators")
            print(f"    Average: {np.mean(lengths):.2f} comparators")
            print(f"    Std: {np.std(lengths):.2f}")
        
        print(f"{'='*70}\n")
        
        return {
            'success_rate': success_rate,
            'results': results,
            'best_length': min([r['num_actions'] for r in successful_results]) if successful_results else None
        }
    
    def visualize_best_solution(self, show_diagram=False, save_path=None):
        """Print the best solution found during training.
        
        Args:
            show_diagram: If True, also show visual diagram
            save_path: Optional path to save the diagram
        """
        if not self.best_actions:
            print("No best solution recorded in checkpoint.")
            return
        
        print(f"\n{'='*70}")
        print(f"Best Solution from Training ({len(self.best_actions)} comparators)")
        print(f"{'='*70}\n")
        
        for i, (a, b) in enumerate(self.best_actions, 1):
            print(f"{i:3d}. Compare-swap({a:2d}, {b:2d})")
        
        print(f"\n{'='*70}\n")
        
        if show_diagram:
            print("\nASCII Diagram:")
            visualize_network_ascii(self.best_actions, self.n)
            print("\nGenerating matplotlib visualization...")
            visualize_network_matplotlib(
                self.best_actions, self.n,
                title=f"Best Solution (Episode {self.episode})",
                save_path=save_path,
                show=True
            )
    
    def visualize_episode_actions(self, actions, show_diagram=True, save_path=None):
        """Visualize the actions from an episode.
        
        Args:
            actions: List of (i, j) action pairs
            show_diagram: If True, show visual diagram
            save_path: Optional path to save the diagram
        """
        if not actions:
            print("No actions to visualize.")
            return
        
        print(f"\n{'='*70}")
        print(f"Episode Actions ({len(actions)} comparators)")
        print(f"{'='*70}\n")
        
        for i, (a, b) in enumerate(actions, 1):
            print(f"{i:3d}. Compare-swap({a:2d}, {b:2d})")
        
        print(f"\n{'='*70}\n")
        
        if show_diagram:
            print("\nASCII Diagram:")
            visualize_network_ascii(actions, self.n)
            print("\nGenerating matplotlib visualization...")
            visualize_network_matplotlib(
                actions, self.n,
                title=f"Episode Solution",
                save_path=save_path,
                show=True
            )
    
    def compare_q_values(self, state=None):
        """Show Q-values for all actions for a given state.
        
        Args:
            state: State to analyze (uses initial state if None)
        """
        if state is None:
            state, _ = self.env.reset()
        
        state_np = state.cpu().numpy() if isinstance(state, torch.Tensor) else state
        state_length = len(state_np)
        
        q_values = self.get_q_values(state, torch.tensor([state_length]))
        q_values = q_values[0]  # Remove batch dimension
        
        # Sort by Q-value
        sorted_indices = np.argsort(q_values)[::-1]  # Descending order
        
        print(f"\n{'='*70}")
        print(f"Q-Values for Current State (state size: {state_length})")
        print(f"{'='*70}\n")
        print(f"{'Rank':<6} {'Action':<8} {'Comparator':<20} {'Q-Value':<12}")
        print(f"{'-'*70}")
        
        for rank, action_idx in enumerate(sorted_indices[:20], 1):  # Top 20
            action_pair = self.env.action_pairs[action_idx]
            q_val = q_values[action_idx]
            print(f"{rank:<6} {action_idx:<8} ({action_pair[0]:2d}, {action_pair[1]:2d}){'':<14} {q_val:>12.6f}")
        
        print(f"\n{'='*70}\n")


def main():
    """Interactive demo of the model player."""
    import sys
    
    # Default checkpoint path
    checkpoint_path = "checkpoints/checkpoint_ep51000.pt"
    
    if len(sys.argv) > 1:
        checkpoint_path = sys.argv[1]
    
    print("="*70)
    print("Sorting Network Model Player")
    print("="*70)
    
    # Load the model
    player = ModelPlayer(checkpoint_path)


    max_reward_actions = []
    max_reward = float('-inf')
    num_case_studies = 91 * 91
    curr_total_studied = 0
    solved = 0
    for i0 in range(14):
        for j0 in range(i0+1, 14):
            for i in range(14):
                for j in range(i+1, 14):
                    curr_total_studied += 1
                    a, b, c = player.given_start_actions([(i0, j0), (i, j)])
                    if c:
                        solved += 1
                    if b > max_reward:
                        max_reward = b
                        max_reward_actions = a
                        print(f"New max reward: {max_reward} with actions: {max_reward_actions}")
                    max_reward = max(max_reward, b)
                    print(f"Progress: {curr_total_studied / num_case_studies}")
                    print(f"Solved: {solved} / {curr_total_studied}")
    print(f"Final max reward: {max_reward} with actions: {max_reward_actions}")
    print(f"Solved: {solved} / {curr_total_studied}")

    exit()
    
    # Show the best solution from training
    player.visualize_best_solution()
    
    # Run a single episode with detailed output
    print("\n" + "="*70)
    print("Running a single episode with the learned policy...")
    print("="*70)
    actions, reward, success = player.run_episode(max_steps=100, greedy=True, verbose=True)
    
    # Show Q-values for initial state
    player.compare_q_values()
    
    # Test multiple episodes
    player.test_multiple_episodes(num_episodes=10, max_steps=100, greedy=False)
    
    # Interactive mode
    print("\n" + "="*70)
    print("Interactive Mode")
    print("="*70)
    print("\nCommands:")
    print("  run [max_steps] [epsilon] - Run an episode")
    print("  test [num_episodes]       - Test multiple episodes")
    print("  qvals                     - Show Q-values for initial state")
    print("  best                      - Show best solution from training")
    print("  visualize [best/last]     - Visualize network diagram")
    print("  save <filename>           - Save last visualization to file")
    print("  quit / exit               - Exit")
    print()
    
    last_actions = None  # Store last episode actions
    
    while True:
        try:
            cmd = input(">>> ").strip()
            
            if not cmd:
                continue
            
            if cmd.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            parts = cmd.split()
            command = parts[0].lower()
            
            if command == 'run':
                max_steps = int(parts[1]) if len(parts) > 1 else 100
                epsilon = float(parts[2]) if len(parts) > 2 else 0.0
                greedy = epsilon == 0.0
                last_actions, reward, success = player.run_episode(
                    max_steps=max_steps, greedy=greedy, epsilon=epsilon, verbose=True
                )
            
            elif command == 'test':
                num_episodes = int(parts[1]) if len(parts) > 1 else 10
                player.test_multiple_episodes(num_episodes=num_episodes, max_steps=100, greedy=True)
            
            elif command == 'qvals':
                player.compare_q_values()
            
            elif command == 'best':
                player.visualize_best_solution()
            
            elif command == 'visualize' or command == 'viz':
                target = parts[1].lower() if len(parts) > 1 else 'best'
                save_path = parts[2] if len(parts) > 2 else None
                
                if target == 'best':
                    player.visualize_best_solution(show_diagram=True, save_path=save_path)
                elif target == 'last':
                    if last_actions:
                        player.visualize_episode_actions(last_actions, show_diagram=True, save_path=save_path)
                    else:
                        print("No episode has been run yet. Use 'run' first.")
                else:
                    print(f"Unknown target: {target}. Use 'best' or 'last'.")
            
            elif command == 'save':
                if len(parts) < 2:
                    print("Usage: save <filename>")
                    continue
                
                filename = parts[1]
                target = parts[2].lower() if len(parts) > 2 else 'best'
                
                if target == 'best':
                    player.visualize_best_solution(show_diagram=False, save_path=filename)
                    visualize_network_matplotlib(
                        player.best_actions, player.n,
                        title=f"Best Solution (Episode {player.episode})",
                        save_path=filename,
                        show=False
                    )
                    print(f"Saved best solution to {filename}")
                elif target == 'last':
                    if last_actions:
                        visualize_network_matplotlib(
                            last_actions, player.n,
                            title=f"Episode Solution",
                            save_path=filename,
                            show=False
                        )
                        print(f"Saved last episode to {filename}")
                    else:
                        print("No episode has been run yet. Use 'run' first.")
            
            else:
                print(f"Unknown command: {command}")
                print("Available commands: run, test, qvals, best, visualize, save, quit")
        
        except KeyboardInterrupt:
            print("\nGoodbye!")
            break
        except Exception as e:
            print(f"Error: {e}")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()

