# sorting_network_env.py

import math
from typing import List, Tuple, Optional

import numpy as np
import torch
from gymnasium import Env, spaces

class SortingNetwork(Env):
    metadata = {"render_modes": []}

    def compute_inversions(self, state: int) -> int:
        num_inversions = 0
        num_seen_ones = 0
        for i in range(32, -1, -1):
            if state & (1 << i):
                num_seen_ones += 1
            else:
                num_inversions += num_seen_ones
        return num_inversions


    def __init__(
        self,
        move_on_factor: float | dict[int, float] = {4: 1.25, 5: 1.25, 6: 1.5, 7: 1.75, 8: 2.0, 9: 2.0, 10: 2.0, 11: 2.0, 12: 2.0, 13: 2.25, 14: 1.0},
        
        terminal_reward: float = 2.0,
        step_penalty: float = 1.0,
        visible_n: int = 14,
        dense_reward: bool = False,
        dense_reward_weight: float = 1.0,
    ):
        super().__init__()
        self.visible_n = visible_n
        expanded_move_on_factor = {}
        if isinstance(move_on_factor, float) or isinstance(move_on_factor, int):
            for n in range(visible_n, 16):
                expanded_move_on_factor[n] = move_on_factor
            self.move_on_factor = expanded_move_on_factor
        else:
            self.move_on_factor = move_on_factor

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.terminal_reward = float(terminal_reward)
        self.step_penalty = step_penalty
        
        self.dense_reward = dense_reward
        self.dense_reward_weight = dense_reward_weight

        self.num_actions = math.comb(self.visible_n, 2)
        self.action_pairs: List[Tuple[int, int]] = [
            (i, j) for i in range(self.visible_n) for j in range(i + 1, self.visible_n)
        ]
        self.action_space = spaces.Discrete(self.num_actions)
        self.observation_space = spaces.Box(
            low=0, high=(1 << self.visible_n) - 1, shape=(1 << self.visible_n,), dtype=np.int64
        )
        self.state_size = 1 << self.visible_n
        # Alias for compatibility with trainer expecting state_space
        self.state_space = self.state_size

        states_np = np.arange(1 << self.visible_n, dtype=np.int64)
        action_step_table_np = np.empty((self.num_actions, 1 << self.visible_n), dtype=np.int64)

        for k, (i, j) in enumerate(self.action_pairs):
            bit_i = (states_np >> i) & 1
            bit_j = (states_np >> j) & 1
            swap_mask = (bit_i == 0) & (bit_j == 1)
            next_state = states_np.copy()
            if np.any(swap_mask):
                next_state[swap_mask] = states_np[swap_mask] ^ ((1 << i) | (1 << j))
            action_step_table_np[k] = next_state

        self.action_step_table = torch.from_numpy(action_step_table_np).to(
            self.device
        )  # [A, S] long

        if self.dense_reward:
            inversions = [self.compute_inversions(i) for i in range(1 << self.visible_n)]
            self.inversions_cache = torch.tensor(
                inversions, dtype=torch.int32, device=self.device
            )
            max_inversions_per_input = int(self.inversions_cache.max().item())
            self.max_inversions = float(max_inversions_per_input * (1 << self.visible_n))
        self.is_sorted_cache = torch.tensor([(i & (i+1)) == 0 for i in range(1 << self.visible_n)], dtype=torch.bool, device=self.device)

        # Mutable env state
        self.state = torch.arange(1 << self.visible_n, dtype=torch.long, device=self.device)
        self.best_known_ = {4: 5, 5: 9, 6: 12, 7: 16, 8: 19, 9: 25, 10: 29, 11: 35, 12: 39, 13: 44, 14: 50 }
        self.actions_taken: List[Tuple[int, int]] = []

        self.best_actions: List[Tuple[int, int]] = []
        self.best_found: float = float("inf")

        print(
            f"✅ Torch SortingNetwork initialized on {self.device}  "
            f"(n={self.visible_n}, states={1 << self.visible_n}, actions={self.num_actions})"
        )


    def _get_observation(self) -> torch.Tensor:
        return self.state

    def step(self, action: int):
        if action >= self.num_actions:
            return self._get_observation(), -self.step_penalty, False

        row = self.action_step_table[action]
        new_state = row[self.state]
        new_state = torch.unique(new_state)

        if self.dense_reward:
            num_inversions = self.inversions_cache[new_state].sum(dtype=torch.int64)
        
        done_tensor = self.is_sorted_cache[new_state]  
        all_done = torch.all(done_tensor)
        if all_done.item() == True:
            done = True
        else:
            done = False

        reward = -self.step_penalty
        if self.dense_reward:
            reward -= (num_inversions.item() / self.max_inversions) * self.dense_reward_weight
        if done:
            reward += self.terminal_reward

        self.state = new_state
        self.actions_taken.append(self.action_pairs[action])

        if done and len(self.actions_taken) < self.best_found:
            self.best_found = len(self.actions_taken)
            self.best_actions = list(self.actions_taken)
            print(
                f"🎉 New best: {self.best_found} comparators "
                f"(target: {self.best_known_[self.visible_n]})"
            )

        observation = self._get_observation()
        if done and len(self.actions_taken) <= int(self.best_known_[self.visible_n] * self.move_on_factor[self.visible_n]):
            print(f"🎉🎉🎉🎉🎉 Declaring victory for n={self.visible_n} 🎉🎉🎉🎉🎉")
            print(f"Best actions: {self.best_actions}")
            self.update_visible_n()

        if self.visible_n >= 13: 
            if done and len(self.actions_taken) <= int(self.best_known_[self.visible_n] * self.move_on_factor[self.visible_n]) + 1:
                print(f"Found known optimal for n={self.visible_n}")
                print(f"Best actions: {self.best_actions}")
                print("Search continues...")

        return observation, reward, done

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = torch.arange(1 << self.visible_n, dtype=torch.long, device=self.device)
        self.actions_taken = []
        return self._get_observation(), {}

    def render(self):
        pass

    def close(self):
        pass

    def update_visible_n(self):
        self.visible_n += 1

        self.num_actions = math.comb(self.visible_n, 2)
        self.action_pairs: List[Tuple[int, int]] = [
            (i, j) for i in range(self.visible_n) for j in range(i + 1, self.visible_n)
        ]
        self.action_space = spaces.Discrete(self.num_actions)
        self.observation_space = spaces.Box(
            low=0, high=(1 << self.visible_n) - 1, shape=(1 << self.visible_n,), dtype=np.int64
        )

        states_np = np.arange(1 << self.visible_n, dtype=np.int64)
        action_step_table_np = np.empty((self.num_actions, 1 << self.visible_n), dtype=np.int64)

        for k, (i, j) in enumerate(self.action_pairs):
            bit_i = (states_np >> i) & 1
            bit_j = (states_np >> j) & 1
            swap_mask = (bit_i == 0) & (bit_j == 1)
            next_state = states_np.copy()
            if np.any(swap_mask):
                next_state[swap_mask] = states_np[swap_mask] ^ ((1 << i) | (1 << j))
            action_step_table_np[k] = next_state

        self.action_step_table = torch.from_numpy(action_step_table_np).to(
            self.device
        )  # [A, S] long

        self.is_sorted_cache = torch.tensor([(i & (i+1)) ==0 for i in range(1 << self.visible_n)], dtype=torch.bool, device=self.device)

        if self.dense_reward:
            inversions = [self.compute_inversions(i) for i in range(1 << self.visible_n)]
            self.inversions_cache = torch.tensor(
                inversions, dtype=torch.int32, device=self.device
            )
            max_inversions_per_input = int(self.inversions_cache.max().item())
            self.max_inversions = float(max_inversions_per_input * (1 << self.visible_n))

        # Mutable env state
        self.state = torch.arange(1 << self.visible_n, dtype=torch.long, device=self.device)
        self.best_known_ = {4: 6, 5: 9, 6: 12, 7: 16, 8: 19, 9: 25, 10: 29, 11: 35, 12: 39, 13: 45, 14: 51 }
        self.actions_taken: List[Tuple[int, int]] = []

        self.best_actions: List[Tuple[int, int]] = []
        self.best_found: float = float("inf")



# test the environment
if __name__ == "__main__":
    move_on_factor = 6
    env = SortingNetwork(move_on_factor=move_on_factor, visible_n=8, terminal_reward=5.0, step_penalty=1.0, dense_reward=True)
    env.reset()
    print(env.state)
    x = None
    num_steps = 0
    import time
    start_time = time.time()
    while env.visible_n <= 14:
        while x is None or not x[2]:
            action = env.action_space.sample()
            x = env.step(action)
            num_steps += 1
        print(f"Step {num_steps} completed for n={env.visible_n}")
        env.reset()
        x = None
    end_time = time.time()
    print(f"Time taken: {end_time - start_time} seconds")
    print(f"Number of steps: {num_steps}")
    print(f"Steps per second: {num_steps / (end_time - start_time)}")
    print(f"Average time per step: {(end_time - start_time) / num_steps} seconds")
    print(env.state)
