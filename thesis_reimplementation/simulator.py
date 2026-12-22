"""Reference PyTorch simulator for Section 3.1 of the thesis."""

from itertools import combinations

import torch


def comparators(width):
    return tuple(combinations(range(width), 2))


class Simulator:
    def __init__(self, width, device='cpu'):
        if not 4 <= width <= 14:
            raise ValueError('width must be between 4 and 14')
        self.width = width
        self.actions = comparators(width)
        self.action_ids = {pair: i for i, pair in enumerate(self.actions)}
        self.initial = torch.arange(1 << width, device=device)
        rows = []
        for i, j in self.actions:
            swap = (self.initial >> i & 1) & (1 ^ (self.initial >> j & 1))
            rows.append(self.initial ^ (swap * ((1 << i) | (1 << j))))
        self.table = torch.stack(rows)
        self.sorted = torch.zeros(1 << width, device=device, dtype=torch.bool)
        self.sorted[[(1 << width) - (1 << k) for k in range(width + 1)]] = True

    def step(self, state, action):
        return self.table[action, state].unique(sorted=True)

    def done(self, state):
        return bool(self.sorted[state].all())

    def prefix(self, pairs):
        state = self.initial
        for pair in pairs:
            state = self.step(state, self.action_ids[tuple(pair)])
        return state
