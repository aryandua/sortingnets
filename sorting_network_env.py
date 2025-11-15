import math
import itertools
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from gym import Env, spaces
from math import comb

def get_num_inversions(val) -> int:
    # 00100 --> 2 inversions
    # 0111000 --> 9 inversions

class SortingNetwork(Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, num_inputs, best_known=None, device="cuda"):
        super().__init__()
        self.device = device

        self.num_inputs = num_inputs
        self.best_known = best_known 

        self.state = torch.arange(self.n_states, device=self.device)
        self.reset_state = self.state.clone()

        # Action space = all pairs (i,j) with i<j
        self.action_pairs = [(i, j) for i in range(num_inputs)
                                      for j in range(i+1, num_inputs)]
        self.action_space = spaces.Discrete(len(self.action_pairs))

        self.inversions_cache = torch.tensor([get_num_inversions(i) for i in range(self.n_states)], device="gpu")
        self.observation_space = spaces.MultiDiscrete(np.array([num_inputs] * self.n_states))

        action_step_table = np.zeros(shape=(self.actions, self.n_states) dtype=np.uint64)
        for action in self.action_pairs:
            for state in self.state.numpy().cpu():
                i, j = action
                if ((state >> i) & 0x1 == 1) && ((state >> j) 0x1 == 0):
                    new_state = state ^ ((1 << i) + (1 << j))
                else:
                    new_state = state
                action_step_table[action][state] = new_state
        self.action_step_table = torch.tensor(action_step_table, device=self.device)

        self.best_actions = []
        self.best_found = float('inf')
        self.actions_taken = []

    def step(self, action):
        """
        1) Identify comparator (i, j)
        2) Compare-and-swap on all rows
        3) Compute inversions
        4) Return shaped reward with progress-based feedback (delta-based)
        """
        i, j = self.action_pairs[action]
        self.actions_taken.append((i, j))

        self.state = self.action_step_table[action][self.state]

        inversions_count = self.inversions_cache[self.state]

        done = (inversions_count == 0)

        # Delta-based reward shaping:
        # Reward is proportional to reduction in inversions, small step penalty,
        # and extra penalty for no-op actions (no row would swap).
        if done:
            reward = 5.0  # Terminal bonus to strongly encourage finishing
            if len(self.actions_taken) < self.best_found:
                self.best_found = len(self.actions_taken)
                self.best_actions = self.actions_taken.copy()
                print(f"🎉 New best found: {self.best_found} comparators (target: {self.best_known})")
        else:
            delta_norm = (prev_inversions - inversions_count) / self.max_inversions
            # Stronger step penalty to better differentiate shorter sequences
            reward = float(delta_norm) - 0.05
            if not any_swap:
                reward -= 0.05
        
        self.prev_inversions = inversions_count
        obs = self._get_observation()
        info = {
            'inversions': inversions_count,
            'prev_inversions': prev_inversions,
            'max_inversions': self.max_inversions,
            'swapped': bool(any_swap.item()),
        }
        return obs, reward, done, False, info

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = self.reset_state.clone()
        self.actions_taken = []
        self.prev_inversions = self.max_inversions
        return self._get_observation(), {}

    def render(self):
        pass

    def close(self):
        pass

    def _get_observation(self):
        """
        Return the entire (2^n, n) bit matrix as a flattened 1D tensor.
        """
        # Always return a torch tensor on the configured device (GPU or CPU)
        return self.state.detach()

    def get_action_mask(self):
        """
        Diagnostics helper: boolean tensor/array of shape [num_actions] where True
        indicates the comparator would perform at least one swap on the current state.
        Does not alter environment state; intended for logging only.
        """
        left = self.state.index_select(1, self._left_idx)   # [2^n, num_actions]
        right = self.state.index_select(1, self._right_idx) # [2^n, num_actions]
        valid = (left > right).any(dim=0)                   # [num_actions]
        return valid