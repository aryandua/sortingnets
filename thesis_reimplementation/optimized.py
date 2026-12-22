"""Compact CPU transitions and pooling without a padded embedding activation."""

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from simulator import comparators
from train import QNetwork


class FastSimulator:
    def __init__(self, width):
        if not 4 <= width <= 14:
            raise ValueError('width must be between 4 and 14')
        self.width = width
        self.actions = comparators(width)
        self.action_ids = {pair: i for i, pair in enumerate(self.actions)}
        words = np.arange(1 << width, dtype=np.int32)
        self.initial = torch.from_numpy(words)
        rows = []
        for i, j in self.actions:
            swap = (words >> i & 1) & (1 ^ (words >> j & 1))
            rows.append(words ^ (swap * ((1 << i) | (1 << j))))
        self.table = np.stack(rows)

    def step(self, state, action):
        tokens = state.numpy()
        moved = self.table[action, tokens]
        if np.array_equal(tokens, moved):
            return state
        return torch.from_numpy(np.unique(moved))

    def done(self, state):
        # Compare-exchanges preserve Hamming weight. At least one output survives
        # for every weight, and the sorted output for each weight always survives.
        return state.numel() == self.width + 1

    def prefix(self, pairs):
        state = self.initial
        for pair in pairs:
            state = self.step(state, self.action_ids[tuple(pair)])
        return state


class FastQNetwork(QNetwork):
    def forward(self, states):
        weight = self.embed.weight
        lengths = np.asarray([state.numel() for state in states], dtype=np.int32)
        offsets = np.empty(len(lengths) + 1, dtype=np.int32)
        offsets[0] = 0
        np.cumsum(lengths, out=offsets[1:])
        flat = torch.cat(states).to(weight.device)
        offsets = torch.from_numpy(offsets).to(device=weight.device, dtype=flat.dtype)
        features = F.embedding_bag(flat, weight, offsets, mode='mean',
                                   include_last_offset=True, padding_idx=self.pad)
        return self.head(features)


class MatrixQNetwork(QNetwork):
    def forward(self, states):
        weight = self.embed.weight
        tokens = pad_sequence(states, batch_first=True, padding_value=self.pad).to(
            device=weight.device, dtype=torch.int64)
        counts = torch.tensor([s.numel() for s in states], device=weight.device).unsqueeze(1)
        membership = weight.new_zeros((len(states), self.pad + 1))
        # Each real token occurs at most once. All padding writes have the same value.
        membership.scatter_(1, tokens, 1.0)
        membership[:, self.pad] = 0
        return self.head((membership @ weight) / counts)
