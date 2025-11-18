# sorting_network_env.py

import math
from typing import List, Tuple, Optional

import numpy as np
import torch
from gym import Env, spaces


def get_num_inversions(val: int, n: int) -> int:
    inversions = 0
    ones_so_far = 0
    for i in range(n):
        if (val >> i) & 1:
            ones_so_far += 1
        else:
            inversions += ones_so_far
    return inversions

class SortingNetwork(Env):
    """
    GPU-friendly Torch environment for learning sorting networks over all 2^n inputs in parallel.

    Observation: LongTensor of shape [2^n], containing the index (0..2^n-1) of each row's current state.
    Action: Discrete comparator (i, j) with 0 <= i < j < n, applied to all rows simultaneously.

    Rewards:
      - step_penalty (small negative each step)
      - +terminal_reward when all rows are sorted
      - (optional) dense reward proportional to the reduction in total inversion count across all rows
    """
    metadata = {"render_modes": []}

    def __init__(
        self,
        num_inputs: int,
        best_known: Optional[int] = None,
        device: Optional[str | torch.device] = None,
        *,
        dense_reward: bool = True,
        terminal_reward: float = 5.0,
        step_penalty: float = 1,
        verbose: bool = False,
        profile_step: bool = False,
    ):
        super().__init__()

        self.num_inputs = int(num_inputs)
        self.best_known = best_known
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.verbose = verbose
        self.profile_step = profile_step

        # Reward config
        self.dense_reward = dense_reward
        self.terminal_reward = float(terminal_reward)
        self.step_penalty = float(step_penalty)
        
        # Profiling data
        self.step_timings = {}
        self.step_counts = {}

        # State/action sizes
        self.n_states = 1 << self.num_inputs                           # 2^n
        self.actions = math.comb(self.num_inputs, 2)                    # n choose 2

        # Enumerate comparator pairs (i, j)
        self.action_pairs: List[Tuple[int, int]] = [
            (i, j) for i in range(self.num_inputs) for j in range(i + 1, self.num_inputs)
        ]
        self.action_space = spaces.Discrete(self.actions)

        # Observation space: indices 0..2^n-1 for each row
        self.observation_space = spaces.Box(
            low=0, high=self.n_states - 1, shape=(self.n_states,), dtype=np.int64
        )

        # ---- Precompute transition table on CPU (vectorized), then move to device ----
        states_np = np.arange(self.n_states, dtype=np.int64)
        action_step_table_np = np.empty((self.actions, self.n_states), dtype=np.int64)

        for k, (i, j) in enumerate(self.action_pairs):
            bit_i = (states_np >> i) & 1
            bit_j = (states_np >> j) & 1
            swap_mask = (bit_i == 1) & (bit_j == 0)
            next_state = states_np.copy()
            if np.any(swap_mask):
                next_state[swap_mask] = states_np[swap_mask] ^ ((1 << i) | (1 << j))
            action_step_table_np[k] = next_state

        self.action_step_table = torch.from_numpy(action_step_table_np).to(
            self.device
        )  # [A, S] long

        # Precompute inversion counts (CPU) and move to device
        inversions_np = np.fromiter(
            (get_num_inversions(s, self.num_inputs) for s in states_np),
            dtype=np.int32,
            count=self.n_states,
        )
        self.inversions_cache = torch.from_numpy(inversions_np).to(self.device)  # [S]
        self.is_sorted_cache = self.inversions_cache.eq(0)                       # [S] bool

        # For each (action, state), whether resulting state is sorted
        # (indexing 1D is_sorted_cache with [A, S] indices yields [A, S] bool)
        self.action_sorted_table = self.is_sorted_cache[self.action_step_table]  # [A, S]

        # Normalization for dense reward (max inversions per input is n*(n-1)/2)
        self.max_inv_per_input = self.num_inputs * (self.num_inputs - 1) // 2
        self.inv_norm = float(self.n_states * self.max_inv_per_input)

        # Mutable env state
        self.state = torch.arange(self.n_states, dtype=torch.long, device=self.device)
        self.visible_n = 4
        self.best_known_ = {4: 6, 5: 9, 6: 12, 7: 16, 8: 19, 9: 25, 10: 29, 11: 35, 12: 39, 13: 45, 14: 51 }
        self.reset_state = self.state.clone()
        self.actions_taken: List[Tuple[int, int]] = []

        # "Best network so far" bookkeeping
        self.best_actions: List[Tuple[int, int]] = []
        self.best_found: float = float("inf")

        if self.verbose:
            print(
                f"✅ Torch SortingNetwork initialized on {self.device}  "
                f"(n={self.num_inputs}, states={self.n_states}, actions={self.actions})"
            )

    # ---- Gym API ----

    def _get_observation(self) -> torch.Tensor:
        # Return a view; training never mutates it in-place.
        return self.state

    def step(self, action: int):
        action = int(action)

        row = self.action_step_table[action]     # [S], long
        new_state = row[self.state]
        
        done_tensor = self.is_sorted_cache[new_state]   # [S] bool
        done = bool(torch.all(done_tensor))

        # Reward: step penalty + (optional) dense improvement + terminal bonus
        reward = -self.step_penalty
        if self.dense_reward:
            prev_inv = self.inversions_cache[self.state].sum()      # scalar tensor
            next_inv = self.inversions_cache[new_state].sum()       # scalar tensor
            delta = (prev_inv.to(torch.float32) - next_inv.to(torch.float32)) / self.inv_norm
            reward += float(delta.item())
        if done:
            reward += self.terminal_reward

        self.state = new_state
        self.actions_taken.append(self.action_pairs[action])

        # Track best
        if done and len(self.actions_taken) < self.best_found:
            self.best_found = len(self.actions_taken)
            self.best_actions = list(self.actions_taken)
            if self.verbose:
                print(
                    f"🎉 New best: {self.best_found} comparators "
                    f"(target: {self.best_known})"
                )

        return self._get_observation(), reward, done

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = self.reset_state.clone()
        self.actions_taken = []
        return self._get_observation(), {}

    def render(self):
        pass

    def close(self):
        pass



# test the environment
if __name__ == "__main__":
    env = SortingNetwork(num_inputs=14, dense_reward=False)
    env.reset()
    print(env.state)
    x = None
    num_steps = 0
    import time
    start_time = time.time()
    for _ in range(10):
        while x is None or not x[2]:
            action = env.action_space.sample()
            x = env.step(action)
            num_steps += 1
        env.reset()
        x = None
    end_time = time.time()
    print(f"Time taken: {end_time - start_time} seconds")
    print(f"Number of steps: {num_steps}")
    print(f"Steps per second: {num_steps / (end_time - start_time)}")
    print(f"Average time per step: {(end_time - start_time) / num_steps} seconds")
    print(env.state)
