import random
import gymnasium as gym
from gymnasium import spaces
import math
import tensorflow as tf

# Enable eager execution (required for Keras 3.x compatibility)
tf.config.run_functions_eagerly(True)
# Also enable eager execution for variables
if hasattr(tf, 'enable_eager_execution'):
    tf.enable_eager_execution()

from math import comb

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Flatten
from tensorflow.keras.optimizers import Adam

from keras import __version__
tf.keras.__version__ = __version__

from rl.agents import DQNAgent, CEMAgent
from rl.policy import BoltzmannQPolicy, EpsGreedyQPolicy, MaxBoltzmannQPolicy
from rl.memory import SequentialMemory, EpisodeParameterMemory

import numpy as np
try:
    import cupy as cp
    CUPY_AVAILABLE = True
except ImportError:
    CUPY_AVAILABLE = False
    cp = np  # Fallback to numpy if cupy not available
import copy

class SortingNetwork(gym.Env):
    def __init__(self, numInputs, bestKnown):
        super(SortingNetwork, self).__init__()

        # Paramters for the Sorting Network
        self.numInputs = numInputs
        self.bestKnown = bestKnown

        # Gym Specifications for this Env
        self.action_space = spaces.Discrete(comb(self.numInputs, 2))
        self.observation_space = spaces.Box(low=0, high=1, shape=(2**self.numInputs, self.numInputs))
        self.reward_range = (-2, 1)

        # The internal state, actions, linearized action lookup table
        self.state = np.array([np.array([int(digit) for digit in format(i, '0{}b'.format(numInputs))], dtype=np.int8) for i in range(2**numInputs)])
        # Use numpy if cupy not available
        if CUPY_AVAILABLE:
            self.powTwo = cp.array([cp.array([2**(self.numInputs-1-i) for i in range(self.numInputs)]) for _ in range(2**self.numInputs)])
        else:
            self.powTwo = np.array([np.array([2**(self.numInputs-1-i) for i in range(self.numInputs)]) for _ in range(2**self.numInputs)])
        self.resetState = self.state.copy()
        self.inversionsCache = self.computeInversionsByRow()

        self.actionsTaken = []
        self.linearized_actions = [(i, j) for i in range(self.numInputs) for j in range(i + 1, self.numInputs)]

        # compute starting inversions, and max inversions
        self.maxInversions = np.sum([comb(self.numInputs, i) * (self.numInputs-i) for i in range(1, self.numInputs)])
        self.prevInversions = self.maxInversions
        self.bestActions = []
        self.bestFound = np.inf


    def computeInversionsByRow(self):
      state_array = cp.asarray(self.state) if CUPY_AVAILABLE else np.asarray(self.state)
      onescount = cp.cumsum(state_array, axis=1) if CUPY_AVAILABLE else np.cumsum(state_array, axis=1)
      result = cp.sum(onescount * (1 - state_array), axis=1) if CUPY_AVAILABLE else np.sum(onescount * (1 - state_array), axis=1)
      return result

    def computeUniqueInversions(self):
      state_array = cp.array(self.state) if CUPY_AVAILABLE else np.array(self.state)
      firstOcc = cp.sum(cp.multiply(self.powTwo, state_array), axis=1) if CUPY_AVAILABLE else np.sum(np.multiply(self.powTwo, state_array), axis=1)
      unique_vals, indices = cp.unique(firstOcc, return_index=True) if CUPY_AVAILABLE else np.unique(firstOcc, return_index=True)
      mask = cp.zeros_like(firstOcc, dtype=bool) if CUPY_AVAILABLE else np.zeros_like(firstOcc, dtype=bool)
      mask[indices] = True
      firstOcc_masked = cp.where(mask, firstOcc, 0) if CUPY_AVAILABLE else np.where(mask, firstOcc, 0)
      if CUPY_AVAILABLE:
          return np.int64(cp.sum(self.inversionsCache[firstOcc_masked]).get())
      else:
          return np.int64(np.sum(self.inversionsCache[firstOcc_masked]))

    def computeInversions(self):
      state_array = cp.array(self.state) if CUPY_AVAILABLE else np.array(self.state)
      x = cp.sum(cp.multiply(self.powTwo, state_array), axis=1).get() if CUPY_AVAILABLE else np.sum(np.multiply(self.powTwo, state_array), axis=1)
      if CUPY_AVAILABLE:
          return np.int64(cp.sum(self.inversionsCache[x]).get())
      else:
          return np.int64(np.sum(self.inversionsCache[x]))

    def computeInversions_legacy(self):
      state_array = cp.asarray(self.state) if CUPY_AVAILABLE else np.asarray(self.state)
      onescount = cp.cumsum(state_array, axis=1) if CUPY_AVAILABLE else np.cumsum(state_array, axis=1)
      result = cp.sum(cp.sum(onescount * (1 - state_array), axis=1)) if CUPY_AVAILABLE else np.sum(np.sum(onescount * (1 - state_array), axis=1))
      if CUPY_AVAILABLE:
          return np.int64(result.get())
      else:
          return np.int64(result)

    def step(self, action):
        i, j = self.linearized_actions[action]
        self.actionsTaken.append((i,j))

        #Compare and Exchange for all states
        ni, nj = self.state[:, i], self.state[:, j]
        self.state[:, i], self.state[:, j] = np.minimum(ni, nj), np.maximum(ni, nj)

        # Calculate reward, and if we are done with the given inversions count
        inversionsCount = self.computeUniqueInversions()
        reward = (-inversionsCount / (self.maxInversions)) - 1
        done = (inversionsCount == 0)
        doneReward = 1

        if done and len(self.actionsTaken) < self.bestFound:
          self.bestFound = len(self.actionsTaken)
          self.bestActions = self.actionsTaken.copy()
          print(f"\nBest found: {self.bestFound}")
          print(self.bestActions)

        self.prevInversions = inversionsCount

        return self.state, doneReward if done else reward, done, False, {}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.state = self.resetState.copy()
        self.actionsTaken = []
        return self.state, {}

    def render(self, mode='human'):
        return

    def close(self):
        return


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
    parser.add_argument("--return_agent", type=bool, default=False)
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
    return_agent = args.return_agent
    
    print("Making Network")
    env_gymnasium = SortingNetwork(networkSize, bestKnown)
    # Wrap for keras-rl2 compatibility
    env = GymCompatWrapper(env_gymnasium)
    states = env.observation_space.shape[0]
    actions = math.comb(networkSize, 2)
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
    if memory_str == "sequential":
        memory = SequentialMemory(limit=50000, window_length=1)
    else:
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