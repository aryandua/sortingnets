# deepq_n.py

import numpy as np
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """
    EXACT same architecture you specified:
      - lookup embedding over all parallel rows (indices 0..2^n-1)
      - sum across rows -> Q(a) for each action
    """
    def __init__(self, n: int, action_space: int):
        super().__init__()
        self.embedding = nn.Embedding(2 ** n, action_space)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: LongTensor of shape [B, 2^n] (or [2^n] which will be broadcasted by caller)
        returns: [B, action_space]
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)
        # [B, 2^n, A] -> sum over rows -> [B, A]
        return torch.sum(self.embedding(x), dim=1)


class ReplayBuffer:
    """
    Fast, pre-allocated ring buffer with compact dtype for states.
    All arrays live on CPU (optionally pinned). Sampling moves to the target device efficiently.
    """

    def __init__(
        self,
        capacity: int,
        state_length: int,
        *,
        state_dtype: np.dtype = np.uint16,
        pin_memory: bool = True,
        device: str | torch.device | None = None,
    ):
        self.capacity = int(capacity)
        self.state_length = int(state_length)
        self.state_dtype = state_dtype
        self.pin_memory = pin_memory

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Preallocate ring arrays
        self.states = np.empty((self.capacity, self.state_length), dtype=self.state_dtype)
        self.actions = np.empty((self.capacity,), dtype=np.int16)
        self.rewards = np.empty((self.capacity,), dtype=np.float32)
        self.next_states = np.empty((self.capacity, self.state_length), dtype=self.state_dtype)
        self.dones = np.empty((self.capacity,), dtype=np.float32)

        self.size = 0
        self.position = 0

        # Optional pinned torch storages for fast transfers
        self._pinned = self.pin_memory and (self.device.type == "cuda")
        self._pin_states = None
        self._pin_next_states = None
        if self._pinned:
            self._pin_states = torch.empty(
                (0,), dtype=torch.int64, pin_memory=True
            )  # placeholders to check property

    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: float):
        idx = self.position

        # Store with compact dtype (caller can pass any int type; we cast)
        self.states[idx, :] = state.astype(self.state_dtype, copy=False)
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.next_states[idx, :] = next_state.astype(self.state_dtype, copy=False)
        self.dones[idx] = float(done)

        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        import random

        assert self.size >= batch_size, "Not enough samples in buffer"

        # Random indices
        idxs = np.array(random.sample(range(self.size), batch_size), dtype=np.int64)

        # Slice CPU arrays (zero copy views)
        s = self.states[idxs]
        a = self.actions[idxs]
        r = self.rewards[idxs]
        ns = self.next_states[idxs]
        d = self.dones[idxs]

        # Move tensors to device, using pinned-memory fast path if on CUDA
        use_cuda = self.device.type == "cuda"

        # NOTE: embeddings expect Long indices
        state_t = torch.from_numpy(s.astype(np.int64, copy=False))
        next_state_t = torch.from_numpy(ns.astype(np.int64, copy=False))
        action_t = torch.from_numpy(a.astype(np.int64, copy=False))
        reward_t = torch.from_numpy(r.astype(np.float32, copy=False))
        done_t = torch.from_numpy(d.astype(np.float32, copy=False))

        if use_cuda:
            state_t = state_t.pin_memory().to(self.device, non_blocking=True)
            next_state_t = next_state_t.pin_memory().to(self.device, non_blocking=True)
            action_t = action_t.pin_memory().to(self.device, non_blocking=True)
            reward_t = reward_t.pin_memory().to(self.device, non_blocking=True)
            done_t = done_t.pin_memory().to(self.device, non_blocking=True)
        else:
            state_t = state_t.to(self.device)
            next_state_t = next_state_t.to(self.device)
            action_t = action_t.to(self.device)
            reward_t = reward_t.to(self.device)
            done_t = done_t.to(self.device)

        return state_t.long(), action_t.long(), reward_t.float(), next_state_t.long(), done_t.float()

    def __len__(self):
        return self.size