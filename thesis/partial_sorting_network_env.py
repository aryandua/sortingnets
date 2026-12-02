# sorting_network_env.py

import math
from typing import List, Tuple

import numpy as np
import torch
from gymnasium import Env, spaces

class PartialSortingNetwork(Env):
    """
    A partial sorting network environment that efficiently handles state spaces.
    
    Key implementation detail:
    - Raw states are integers (bit patterns) from 0 to 2^n - 1
    - We only track reachable states after applying known comparators
    - State indices: 0 to len(valid_states) - 1
    - state_to_index: maps raw state number -> state index
    - valid_states: list of raw state numbers (indexed by state index)
    - self.state: stores state indices, NOT raw state numbers
    - action_step_table: maps (action_idx, state_idx) -> next_state_idx
    """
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
        use_known_comparators: int = 0,
        terminal_reward: float = 2.0,
        step_penalty: float = 1.0,
        visible_n: int = 14,
        dense_reward: bool = False,
        dense_reward_weight: float = 1.0,
    ):
        super().__init__()
        self.visible_n = visible_n


        self.known_networks = {
            12: [(0,8),(1,7),(2,6),(3,11),(4,10),(5,9),
                (0,1),(2,5),(3,4),(6,9),(7,8),(10,11),
                (0,2),(1,6),(5,10),(9,11),
                (0,3),(1,2),(4,6),(5,7),(8,11),(9,10),
                (1,4),(3,5),(6,8),(7,10),
                (1,3),(2,5),(6,9),(8,10),
                (2,3),(4,5),(6,7),(8,9),
                (4,6),(5,7),
                (3,4),(5,6),(7,8)],
            18: [(0,1),(2,3),(4,5),(6,7),(8,9),(10,11),(12,13),(14,15),(16,17),
                (0,2),(1,3),(4,12),(5,13),(6,8),(9,11),(14,16),(15,17),
                (0,14),(1,16),(2,15),(3,17),
                (0,6),(1,10),(2,9),(7,16),(8,15),(11,17),
                (1,4),(3,9),(5,7),(8,14),(10,12),(13,16),
                (0,1),(2,5),(3,13),(4,14),(7,9),(8,10),(12,15),(16,17),
                (1,2),(3,5),(4,6),(11,13),(12,14),(15,16),
                (4,8),(5,12),(6,10),(7,11),(9,13),
                (1,4),(2,8),(3,6),(5,7),(9,15),(10,12),(11,14),(13,16),
                (2,4),(5,8),(6,10),(7,11),(9,12),(13,15),
                (3,5),(6,8),(7,10),(9,11),(12,14),
                (3,4),(5,6),(7,8),(9,10),(11,12),(13,14)]
        }

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.terminal_reward = float(terminal_reward)
        self.step_penalty = step_penalty
        self.use_known_comparators = use_known_comparators
        
        self.dense_reward = dense_reward
        self.dense_reward_weight = dense_reward_weight

        self.num_actions = math.comb(self.visible_n, 2)
        self.action_pairs: List[Tuple[int, int]] = [
            (i, j) for i in range(self.visible_n) for j in range(i + 1, self.visible_n)
        ]
        self.action_space = spaces.Discrete(self.num_actions)
        
        states_np = np.arange(1 << self.visible_n, dtype=np.int64)
        if self.visible_n in self.known_networks and self.use_known_comparators > 0:
            for idx, comparator in enumerate(self.known_networks[self.visible_n]):
                if idx >= self.use_known_comparators:
                    break
                i, j = comparator
                bit_i = (states_np >> i) & 1
                bit_j = (states_np >> j) & 1
                swap_mask = (bit_i == 0) & (bit_j == 1)
                states_np[swap_mask] = states_np[swap_mask] ^ ((1 << i) | (1 << j))
                states_np = np.unique(states_np)
        else: 
            print(f"WARNING: No known networks found for n={self.visible_n}")
            exit()
        
        # Store the initial raw states before computing valid reachable states
        self.reset_state = states_np.copy()
        initial_state_size = len(states_np)
        print(f"Initial state size after known comparators: {initial_state_size} (from original {1 << self.visible_n})")
        print(f"Initial problem log2(n) = {self.visible_n}, after known comparators log2(n) ≈ {int(np.log2(initial_state_size))}")

        all_states = set()

        def get_valid_states(curr_states: set):
            next_states = set()
            for curr_state in curr_states:
                for action in self.action_pairs:
                    i, j = action
                    if curr_state & (1 << i) == 0 and curr_state & (1 << j) != 0:
                        next_state = curr_state ^ ((1 << i) | (1 << j))
                        next_states.add(next_state)
                    else:
                        next_states.add(curr_state)
            
            new_states_to_explore = set()
            for next_state in next_states:
                if next_state not in all_states:
                    all_states.add(next_state)
                    new_states_to_explore.add(next_state)

            print("Exploring ", len(new_states_to_explore), " new states")
            
            if new_states_to_explore:
                get_valid_states(new_states_to_explore)


        initial_state = set(i for i in states_np)
        get_valid_states(initial_state)
        self.valid_states = list(all_states)
        self.valid_states.sort()
        
        # Now we know the actual state size after exploring reachable states
        self.state_size = len(self.valid_states)
        # Alias for compatibility with trainer expecting state_space
        self.state_space = self.state_size
        print(f"Total reachable states: {self.state_size}")
        print(f"Effective problem log2(n) ≈ {int(np.log2(self.state_size))}")
        
        # Set observation space now that we know the state_size
        # Observation is a tensor of state indices currently active
        self.observation_space = spaces.Box(
            low=0, high=self.state_size - 1, shape=(self.state_size,), dtype=np.int64
        )

        # Create mapping from raw state number to index in valid_states
        self.state_to_index = {state: idx for idx, state in enumerate(self.valid_states)}
        
        # Create mapping from indices back to raw states (for convenience)
        self.valid_states_np = np.array(self.valid_states, dtype=np.int64)

        # Build action step table: maps (action_idx, state_idx) -> next_state_idx
        action_step_table_np = np.empty((self.num_actions, len(self.valid_states)), dtype=np.int64)

        for k, (i, j) in enumerate(self.action_pairs):
            # For each valid state, compute the next state after applying comparator (i,j)
            for state_idx, raw_state in enumerate(self.valid_states):
                bit_i = (raw_state >> i) & 1
                bit_j = (raw_state >> j) & 1
                
                # Swap if bit_i is 0 and bit_j is 1
                if bit_i == 0 and bit_j == 1:
                    next_raw_state = raw_state ^ ((1 << i) | (1 << j))
                else:
                    next_raw_state = raw_state
                
                # Map the next raw state to its index
                next_state_idx = self.state_to_index[next_raw_state]
                action_step_table_np[k, state_idx] = next_state_idx

        self.action_step_table = torch.from_numpy(action_step_table_np).to(
            self.device
        )

        if self.dense_reward:
            inversions = [self.compute_inversions(state) for state in self.valid_states]
            self.inversions_cache = torch.tensor(
                inversions, dtype=torch.int32, device=self.device
            )
            max_inversions_per_input = int(self.inversions_cache.max().item())
            self.max_inversions = float(max_inversions_per_input * len(self.valid_states))
        self.is_sorted_cache = torch.tensor([(state & (state+1)) == 0 for state in self.valid_states], dtype=torch.bool, device=self.device)

        # Convert reset_state (raw state numbers) to state indices
        self.reset_state_indices = np.array([self.state_to_index[s] for s in self.reset_state], dtype=np.int64)
        
        # Mutable env state (now stores state indices, not raw state numbers)
        self.state = torch.from_numpy(self.reset_state_indices.copy()).to(self.device)
        self.best_known_ = {4: 5, 5: 9, 6: 12, 7: 16, 8: 19, 9: 25, 10: 29, 11: 35, 12: 39, 13: 44, 14: 50, 15: 55, 16: 59, 17: 70, 18: 76}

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
        assert action < self.num_actions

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
            print("Best actions: ", self.best_actions)

        observation = self._get_observation()
        if done and len(self.actions_taken) + self.use_known_comparators <= self.best_known_[self.visible_n]:
            print(f"🎉🎉🎉🎉🎉 Declaring victory for n={self.visible_n} 🎉🎉🎉🎉🎉")
            print(f"Best actions: {self.best_actions}")

        if self.visible_n >= 13: 
            if done and len(self.actions_taken) + self.use_known_comparators <= self.best_known_[self.visible_n] + 1:
                print(f"Found known optimal for n={self.visible_n}")
                print(f"Best actions: {self.best_actions}")
                print("Search continues...")

        return observation, reward, done

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = torch.from_numpy(self.reset_state_indices.copy()).to(self.device)
        self.actions_taken = []
        return self._get_observation(), {}

    def render(self):
        pass

    def close(self):
        pass



# test the environment
if __name__ == "__main__":
    use_known_comparators = 43
    env = PartialSortingNetwork(visible_n=18, use_known_comparators=use_known_comparators)
    print(len(env.known_networks[env.visible_n]) - use_known_comparators)
    env.reset()
    print(env.state)
