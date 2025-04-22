import torch.nn as nn
import torch.nn.functional as F
from sorting_network_env import SortingNetwork
import torch
import numpy as np

class QNetwork(nn.Module):
    def __init__(self, input_dim, output_dim, layer_size=256, num_layers=2):
        super().__init__()
        layers = []
        in_dim = input_dim

        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, layer_size))
            layers.append(nn.ReLU())
            in_dim = layer_size

        layers.append(nn.Linear(in_dim, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
    

class ReplayBuffer:
    def __init__(self, capacity, device="cuda"):
        self.capacity = capacity
        self.device = device
        self.buffer = []
        self.position = 0

    def push(self, state, action, reward, next_state, done):
        if len(self.buffer) < self.capacity:
            self.buffer.append(None)
        self.buffer[self.position] = (state, action, reward, next_state, done)
        self.position = (self.position + 1) % self.capacity

    def sample(self, batch_size):
        import random
        batch = random.sample(self.buffer, batch_size)
        state, action, reward, next_state, done = map(np.array, zip(*batch))

        # Convert to torch
        state = torch.from_numpy(state).float().to(self.device)
        action = torch.from_numpy(action).long().to(self.device)
        reward = torch.from_numpy(reward).float().to(self.device)
        next_state = torch.from_numpy(next_state).float().to(self.device)
        done = torch.from_numpy(done).float().to(self.device)

        return state, action, reward, next_state, done

    def __len__(self):
        return len(self.buffer)
