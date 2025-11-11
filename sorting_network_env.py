import math
import itertools
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from gym import Env, spaces
from math import comb


class SortingNetwork(Env):
    metadata = {"render_modes": ["human"]}

    def __init__(self, num_inputs, best_known=None, device="cuda", return_gpu_tensors=True):
        super().__init__()
        self.device = device
        self.return_gpu_tensors = return_gpu_tensors  # Performance optimization flag

        self.num_inputs = num_inputs
        self.best_known = best_known  # Not strictly used for logic, just info

        # Number of possible states = 2^n
        self.n_states = 2 ** num_inputs

        # Generate all bit patterns [0..2^n-1], each as an n-bit vector
        # shape: (2^n, n)
        all_indices = torch.arange(self.n_states, device=self.device)
        self.state = self._int_to_bits(all_indices, num_inputs)  # [2^n, n]
        self.reset_state = self.state.clone()

        # Action space = all pairs (i,j) with i<j
        self.action_pairs = [(i, j) for i in range(num_inputs)
                                      for j in range(i+1, num_inputs)]
        self.action_space = spaces.Discrete(len(self.action_pairs))

        # Observations = entire (2^n, n) matrix. We'll flatten to 1D for the agent.
        low = np.zeros((self.n_states * num_inputs,), dtype=np.float32)
        high = np.ones((self.n_states * num_inputs,), dtype=np.float32)
        self.observation_space = spaces.Box(low=low, high=high, dtype=np.float32)

        # Precompute maximum inversions
        # maxInversions = sum_{k=1..(n-1)} [comb(n,k)*(n-k)] is an upper bound
        # but let's just compute the total from the unsorted initial patterns:
        self.max_inversions = self._compute_unique_inversions(self.state)
        self.prev_inversions = self.max_inversions

        # For tracking best discovered solutions
        self.best_actions = []
        self.best_found = float('inf')
        self.actions_taken = []

    def _int_to_bits(self, x, n):
        """
        Convert an integer tensor x into an [len(x), n] bit tensor,
        where n is the bit-width.
        """
        # x is shape [len], each row is a single integer
        # We want shape [len, n], with 0/1 bits
        # Torch built-in: torch.binary_encode only for strings, so we do manual.
        # Easiest: shift and mask each bit from right-to-left
        # But let's do vectorized approach:
        # (x.unsqueeze(1) >> torch.arange(n)[None,:]) & 1
        # then flip left-right. We'll do it directly:
        bits = (x.unsqueeze(1) >> torch.arange(n, device=self.device)) & 1
        # bits is shape [batch, n] from LSB -> MSB, we might want to flip columns:
        bits = torch.flip(bits, dims=(1,)).float()
        return bits

    def _bits_to_int(self, bits):
        """
        Convert an [batch, n]-shaped bit tensor to an integer tensor shape [batch].
        bits are from left->right, i.e. bits[:,0] is the most significant bit.
        """
        n = bits.size(1)
        powers = 2 ** torch.arange(n-1, -1, -1, device=self.device).float()
        # multiply and sum
        return torch.sum(bits * powers, dim=1)

    def _compute_unique_inversions(self, state_tensor):
        """
        State_tensor: shape [2^n, n], all bit patterns. Some might be duplicates,
        but typically they are unique. We'll interpret them as unique anyway.

        We'll do the standard "count inversions in each row" across n bits
        and sum them up. Or do a partial "unique" approach as the original code did.
        """
        # The environment's negative reward is - (inversions / max_inversions) - 1
        # For speed, we do standard "count inversions" across each row:
        #   inversions(row) = sum_i sum_j [i<j and row[i] > row[j]]
        # But that is O(n^2 * 2^n) if done naively.

        # The original code does a cumsum trick:
        #   onescount = cumsum(row, dim=1)
        #   row_inversions = sum(onescount * (1 - row))
        # We'll do that in vectorized form:
        onescount = torch.cumsum(state_tensor, dim=1)
        inv_each = onescount * (1.0 - state_tensor)
        inv_sum_per_row = torch.sum(inv_each, dim=1)
        total_inv = torch.sum(inv_sum_per_row)
        return total_inv.item()  # returns a Python float

    def step(self, action):
        """
        1) Identify comparator (i, j)
        2) Compare-and-swap on all rows
        3) Compute inversions
        4) Return shaped reward with progress-based feedback
        """
        i, j = self.action_pairs[action]
        self.actions_taken.append((i, j))

        # Compare-and-swap in parallel
        left_bits = self.state[:, i]
        right_bits = self.state[:, j]

        # new_left = min(left, right), new_right = max(left, right)
        new_left = torch.minimum(left_bits, right_bits)
        new_right = torch.maximum(left_bits, right_bits)
        self.state[:, i] = new_left
        self.state[:, j] = new_right

        # Compute new unique inversions
        inversions_count = self._compute_unique_inversions(self.state)

        done = (inversions_count == 0)
        
        # Simple sparse reward: negative of remaining inversions ratio, big bonus when done
        if done:
            reward = 10.0  # Large positive reward for success
            
            # Update best-known if needed
            if len(self.actions_taken) < self.best_found:
                self.best_found = len(self.actions_taken)
                self.best_actions = self.actions_taken.copy()
                print(f"🎉 New best found: {self.best_found} comparators (target: {self.best_known})")
        else:
            # Simple penalty: negative inversions remaining (normalized)
            reward = -(inversions_count / self.max_inversions) - 0.01  # Small step penalty
        
        self.prev_inversions = inversions_count
        obs = self._get_observation()
        info = {
            'inversions': inversions_count,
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
        
        Performance modes:
        - return_gpu_tensors=True: Returns GPU tensor (fast, avoids CPU↔GPU transfers)
        - return_gpu_tensors=False: Returns numpy array (compatible, but slow)
        """
        if self.return_gpu_tensors:
            # Fast path: keep data on GPU, return as tensor
            # This avoids expensive GPU→CPU→GPU transfers
            return self.state.view(-1).detach()
        else:
            # Slow path: convert to numpy (for compatibility)
            # This causes GPU→CPU transfer every step
            return self.state.view(-1).detach().cpu().numpy().astype(np.float32)