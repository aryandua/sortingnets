import gymnasium as gym
from gymnasium import spaces
import math
from math import comb

import numpy as np
import torch

# TensorFlow/Keras imports only needed for keras-rl2 path
# Will be conditionally imported if needed

class SortingNetwork(gym.Env):
    def __init__(self, numInputs, bestKnown, curriculum_file=None, curriculum_warmup_steps=0):
        super(SortingNetwork, self).__init__()

        # Paramters for the Sorting Network
        self.numInputs = numInputs
        self.bestKnown = bestKnown
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Curriculum training parameters
        self.curriculum_examples = []  # List of example sorting networks, each is a list of (i,j) tuples
        self.curriculum_warmup_steps = curriculum_warmup_steps
        self.curriculum_steps_taken = 0  # Track curriculum steps separately (doesn't count toward RL training)
        self.agent_steps_taken = 0  # Track agent's actual decision steps
        self.current_curriculum_example = None  # Current example being used
        self.curriculum_step_in_example = 0  # Step within current example
        self.curriculum_example_index = 0  # Which curriculum example to use next (sequential order)
        
        # Load curriculum from file if provided
        print(f"Curriculum file: {curriculum_file}")
        if curriculum_file is not None:
            self.load_curriculum_from_file(curriculum_file)

        # Gym Specifications for this Env
        self.action_space = spaces.Discrete(comb(self.numInputs, 2))
        self.observation_space = spaces.Box(low=0, high=1, shape=(2**self.numInputs, self.numInputs))
        self.reward_range = (-2, 1)

        # The internal state, actions, linearized action lookup table
        state_np = np.array(
            [np.array([int(digit) for digit in format(i, '0{}b'.format(numInputs))], dtype=np.int8)
             for i in range(2**numInputs)]
        )
        self.state_t = torch.tensor(state_np, dtype=torch.long, device=self.device)

        print(self.state_t)

        # Binary weights for interpreting rows as integers (no need to repeat by rows)
        self.powWeights_t = torch.tensor(
            [2**(self.numInputs - 1 - i) for i in range(self.numInputs)],
            dtype=torch.long,
            device=self.device
        )
        self.resetState_t = self.state_t.clone()
        self.inversionsCache = self.computeInversionsByRow()

        self.actionsTaken = []
        self.linearized_actions = [(i, j) for i in range(self.numInputs) for j in range(i + 1, self.numInputs)]

        # compute starting inversions, and max inversions
        self.maxInversions = np.sum([comb(self.numInputs, i) * (self.numInputs-i) for i in range(1, self.numInputs)])
        self.prevInversions = self.maxInversions
        self.bestActions = []
        self.bestFound = np.inf

    def load_curriculum_from_file(self, filepath):
        """
        Load curriculum examples from a file.
        File format: Each line contains one sorting network as a sequence of comparators.
        Format: (i1,j1) (i2,j2) (i3,j3) ... or (i1, j1) (i2, j2) (i3, j3) ...
        Example: (0,1) (2,3) (0,2) (1,3) (1,2)
        """
        import os
        import re
        print(f"Loading curriculum from {filepath}")
        if not os.path.exists(filepath):
            print(f"Warning: Curriculum file {filepath} not found. No curriculum loaded.")
            return
        
        with open(filepath, 'r') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):  # Skip empty lines and comments
                    continue
                
                # Parse the line: extract all (i,j) pairs using regex
                # Matches (digit(s), optional spaces, digit(s))
                example = []
                pattern = r'\((\d+)\s*,\s*(\d+)\)'
                matches = re.findall(pattern, line)
                for match in matches:
                    i, j = int(match[0]), int(match[1])
                    example.append((i, j))
                
                if example:  # Only add non-empty examples
                    self.curriculum_examples.append(example)
        
        if self.curriculum_examples:
            print(f"Loaded {len(self.curriculum_examples)} curriculum examples from {filepath}")
        else:
            print(f"Warning: No valid curriculum examples found in {filepath}")
            exit(1)

    def computeInversionsByRow(self):
      # onescount[k] = number of ones up to column k (inclusive) per row
      onescount = torch.cumsum(self.state_t, dim=1)
      # count inversions per row: for every 1 followed by a 0
      result = torch.sum(onescount * (1 - self.state_t), dim=1)
      return result  # torch.long tensor on device

    def computeUniqueInversions(self):
      # Interpret each row as an integer using binary weights
      firstOcc_t = torch.sum(self.state_t * self.powWeights_t, dim=1)
      unique_vals_t = torch.unique(firstOcc_t)
      # Sum inversions only over unique rows
      total = torch.sum(self.inversionsCache[unique_vals_t.long()])
      return np.int64(int(total.item()))

    def computeInversions(self):
      x_t = torch.sum(self.state_t * self.powWeights_t, dim=1).long()
      total = torch.sum(self.inversionsCache[x_t])
      return np.int64(int(total.item()))

    def computeInversions_legacy(self):
      onescount = torch.cumsum(self.state_t, dim=1)
      total = torch.sum(torch.sum(onescount * (1 - self.state_t), dim=1))
      return np.int64(int(total.item()))

    def step(self, action):
        # Curriculum training: force specific actions during warmup
        using_curriculum = False
        if (self.curriculum_examples and 
            self.curriculum_steps_taken < self.curriculum_warmup_steps and 
            self.current_curriculum_example is not None):
            # Use curriculum action instead of agent's action
            if self.curriculum_step_in_example < len(self.current_curriculum_example):
                i, j = self.current_curriculum_example[self.curriculum_step_in_example]
                self.curriculum_step_in_example += 1
                self.curriculum_steps_taken += 1
                using_curriculum = True
                # Convert (i,j) to action index for logging purposes
                try:
                    action = self.linearized_actions.index((i, j))
                except ValueError:
                    # If action not in valid actions, use agent's action
                    i, j = self.linearized_actions[action]
                    using_curriculum = False
            else:
                # Reached end of curriculum example, use agent's action
                i, j = self.linearized_actions[action]
        else:
            i, j = self.linearized_actions[action]
        
        if not using_curriculum:
            self.agent_steps_taken += 1
        
        self.actionsTaken.append((i,j))

        #Compare and Exchange for all states
        # Must clone to avoid aliasing bug where modifying column i affects the view of column j
        ni, nj = self.state_t[:, i].clone(), self.state_t[:, j].clone()
        self.state_t[:, i] = torch.minimum(ni, nj)
        self.state_t[:, j] = torch.maximum(ni, nj)
        inversions = self.computeInversions()
        done = (inversions == 0)

        step_penalty = 1 / self.max_ep_steps

        # Apply penalty
        reward = -step_penalty

        if done:
            reward = 1.0

            # Track new global best but do NOT use for RL reward
            if step_count < self.bestFound:
                self.bestFound = step_count
                self.bestActions = self.actionsTaken.copy()
                print(f"\nNew global best: {self.bestFound}")
                print(self.bestActions)

        # Save inversion count
        self.prevInversions = inversions

        # Return step
        return self._get_obs(), reward, done, False, {}



    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state_t = self.resetState_t.clone()
        self.actionsTaken = []
        
        # Select the next curriculum example in order for this episode if in warmup period
        if self.curriculum_examples and self.curriculum_steps_taken < self.curriculum_warmup_steps:
            # Use examples sequentially instead of randomly
            idx = self.curriculum_example_index % len(self.curriculum_examples)
            self.current_curriculum_example = self.curriculum_examples[idx]
            self.curriculum_example_index += 1
            self.curriculum_step_in_example = 0
        else:
            self.current_curriculum_example = None
            self.curriculum_step_in_example = 0
        
        return self._get_obs(), {}

    def render(self, mode='human'):
        return

    def close(self):
        return

    def _get_obs(self):
        # Return numpy float32 array for Keras compatibility
        # print("Bad! Had to move to CPU")
        return self.state_t.to(dtype=torch.float32).detach().cpu().numpy()
    
    def is_using_curriculum(self):
        """Check if curriculum is currently active."""
        return (self.curriculum_examples and 
                self.curriculum_steps_taken < self.curriculum_warmup_steps and
                self.current_curriculum_example is not None)
    
    def get_curriculum_stats(self):
        """Get statistics about curriculum usage."""
        return {
            'curriculum_steps': self.curriculum_steps_taken,
            'agent_steps': self.agent_steps_taken,
            'total_examples_loaded': len(self.curriculum_examples),
            'curriculum_complete': self.curriculum_steps_taken >= self.curriculum_warmup_steps,
            'currently_active': self.is_using_curriculum()
        }


# Wrapper to make gymnasium environment compatible with keras-rl2 (which expects old gym API)
class GymCompatWrapper:
    """Wrapper to convert gymnasium API to old gym API for keras-rl2 compatibility"""
    def __init__(self, env):
        self.env = env
        self.action_space = env.action_space
        self.observation_space = env.observation_space
        self.reward_range = env.reward_range
        
    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        done = terminated or truncated
        return obs, reward, done, info
    
    def reset(self):
        obs, info = self.env.reset()
        return obs
    
    def render(self, mode='human'):
        return self.env.render(mode)
    
    def close(self):
        return self.env.close()

import argparse
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--networkSize", type=int, default=6)
    parser.add_argument("--bestKnown", type=int, default=12)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--layerSize", type=int, default=512)
    parser.add_argument("--policy", type=str, default="boltzmann")
    parser.add_argument("--memory", type=str, default="sequential")
    parser.add_argument("--warmup", type=int, default=1000)
    parser.add_argument("--tm_update", type=int, default=1000)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--steps", type=int, default=10000)
    parser.add_argument("--max_ep_steps", type=int, default=1000)
    parser.add_argument("--NL_activation", type=str, default="relu")
    parser.add_argument("--agent_lib", type=str, default="sb3", choices=["sb3", "keras"])
    parser.add_argument("--sb3_device", type=str, default="auto")
    parser.add_argument("--return_agent", action="store_true", help="Return agent object instead of just results")
    parser.add_argument("--curriculum_warmup", type=int, default=0, help="Number of warmup steps to use curriculum actions")
    parser.add_argument("--curriculum_file", type=str, default=None, help="Path to file containing curriculum examples")
    args = parser.parse_args()
    
    networkSize = args.networkSize
    bestKnown = args.bestKnown
    layers = args.layers
    layerSize = args.layerSize
    policy_str = args.policy
    memory_str = args.memory
    warmup = args.warmup
    tm_update = args.tm_update
    lr = args.lr
    steps = args.steps
    max_ep_steps = args.max_ep_steps
    NL_activation = args.NL_activation
    agent_lib = args.agent_lib
    sb3_device = args.sb3_device
    return_agent = args.return_agent
    curriculum_warmup = args.curriculum_warmup
    curriculum_file = args.curriculum_file
    
    print("Making Network")
    base_env = SortingNetwork(networkSize, bestKnown, 
                              curriculum_file=curriculum_file,
                              curriculum_warmup_steps=curriculum_warmup)
    states = base_env.observation_space.shape[0]
    actions = math.comb(networkSize, 2)

    if agent_lib == "sb3":
        try:
            from stable_baselines3 import DQN as SB3DQN
            from stable_baselines3.common.evaluation import evaluate_policy
            from gymnasium.wrappers import TimeLimit
        except Exception as e:
            print(f"SB3 not available ({e}), falling back to keras-rl2.")
            agent_lib = "keras"

    if agent_lib == "sb3":
        # SB3 uses Gymnasium natively; optionally limit episode steps
        env_sb3 = base_env if max_ep_steps is None else TimeLimit(base_env, max_episode_steps=max_ep_steps)

        # Map activation
        act_map = {
            "relu": torch.nn.ReLU,
            "tanh": torch.nn.Tanh,
            "elu": torch.nn.ELU,
            "leaky_relu": torch.nn.LeakyReLU,
            "sigmoid": torch.nn.Sigmoid,
        }
        act_cls = act_map.get(NL_activation.lower(), torch.nn.ReLU)

        # Build network architecture: alternate layerSize and 4*layerSize
        net_arch = []
        for i in range(layers):
            net_arch.append(layerSize if i % 2 == 0 else 4 * layerSize)

        policy_kwargs = {
            "net_arch": net_arch,
            "activation_fn": act_cls,
        }

        # ---------- CURRICULUM-AWARE DQN SETTINGS ----------
        # Curriculum ends at curriculum_warmup steps
        # → learning starts exactly at that time
        learning_starts = args.curriculum_warmup

        # Spread exploration decay across the entire training
        # so epsilon is still high when curriculum ends
        exploration_fraction = 1.0     # full training duration
        exploration_initial_eps = 1.0
        exploration_final_eps = 0.05
        # ----------------------------------------------------

        print("Building SB3 DQN (PyTorch) with curriculum-aware warmup")

        model = SB3DQN(
            "MlpPolicy",
            env_sb3,
            learning_rate=lr,
            buffer_size=50000,
            train_freq=1,
            gradient_steps=1,
            target_update_interval=tm_update,
            verbose=1,
            policy_kwargs=policy_kwargs,
            device=sb3_device,

            # === CRITICAL FIXES FOR CURRICULUM RL ===
            learning_starts=learning_starts,
            exploration_fraction=exploration_fraction,
            exploration_initial_eps=exploration_initial_eps,
            exploration_final_eps=exploration_final_eps,
        )

        print("Running learn()")
        model.learn(total_timesteps=steps, progress_bar=False)
        print("Evaluating")
        mean_reward, _ = evaluate_policy(model, env_sb3, n_eval_episodes=10)

        if return_agent:
            return mean_reward, env_sb3, model
        else:
            return mean_reward, env_sb3

    # Keras-RL2 path (TensorFlow/Keras)
    # Import TensorFlow/Keras only when needed
    import tensorflow as tf
    tf.config.run_functions_eagerly(True)
    if hasattr(tf, 'enable_eager_execution'):
        tf.enable_eager_execution()
    
    from tensorflow.keras.models import Sequential
    from tensorflow.keras.layers import Dense, Flatten
    from tensorflow.keras.optimizers import Adam
    from keras import __version__
    tf.keras.__version__ = __version__
    
    from rl.agents import DQNAgent
    from rl.policy import BoltzmannQPolicy, EpsGreedyQPolicy, MaxBoltzmannQPolicy
    from rl.memory import SequentialMemory
    
    # Wrap for keras-rl2 compatibility
    env = GymCompatWrapper(base_env)
    model = Sequential()

    print("Making model")
    model.add(Flatten(input_shape=(1,) + env.observation_space.shape))

    for i in range(layers):
        model.add(Dense(layerSize, activation=NL_activation))

    model.add(Dense(actions, activation="linear"))
    
    # Build the model (required for Keras 3.x) - call with dummy input to initialize weights
    dummy_input = np.zeros((1, 1) + env.observation_space.shape, dtype=np.float32)
    _ = model(dummy_input)
    # Force weight initialization by accessing them
    _ = [w for w in model.weights]

    # Create policy object
    if policy_str == "boltzmann":
        policy = BoltzmannQPolicy()
    elif policy_str == "eps_greedy":
        policy = EpsGreedyQPolicy()
    elif policy_str == "max_boltzmann":
        policy = MaxBoltzmannQPolicy()
    else:
        policy = BoltzmannQPolicy()

    # Create memory object
    # Note: Only SequentialMemory is appropriate for DQN
    # EpisodeParameterMemory is for policy gradient methods, not value-based RL
    memory = SequentialMemory(limit=50000, window_length=1)

    agent = DQNAgent(
        model=model,
        memory=memory,
        policy=policy,
        nb_actions=actions,
        nb_steps_warmup=warmup,
        target_model_update=tm_update
    )

    print("Running compile")
    agent.compile(Adam(learning_rate=lr))
    print("Running fit")

    if max_ep_steps is None:
        agent.fit(env, nb_steps=steps, visualize=False, verbose=1)
    else:
        agent.fit(env, nb_steps=steps, visualize=False, verbose=1, nb_max_episode_steps=max_ep_steps)

    results = agent.test(env, nb_episodes=10, nb_max_episode_steps=40, verbose=0, visualize=False)
    if return_agent:
        return np.mean(results.history["episode_reward"]), env, agent
    else:
        return np.mean(results.history["episode_reward"]), env

if __name__ == "__main__":
    main()