# deepq_n.py

import numpy as np
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    def __init__(self, n: int, action_space: int, embed_dim: int):
        super().__init__()
        # padding_idx=0 keeps the 0-embedding at zero (for padding in ReplayBuffer)
        self.embedding = nn.Embedding(2 ** n, embed_dim, padding_idx=0)
        self.linear_proj = nn.Linear(embed_dim, action_space)
        self.n = n

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: LongTensor of shape [B, 2^n] (or [2^n] which will be broadcasted by caller)
        returns: [B, action_space]
        """
        if x.dim() == 1:
            x = x.unsqueeze(0)

        # [B, 2^n, A] -> sum over rows -> [B, A]
        # return self.linear_proj(self.glu2(self.ff0(self.glu1(torch.sum(self.embedding(x), dim=1)))))
        return self.linear_proj(torch.sum(self.embedding(x), dim=1))



class ReplayBuffer:
    """
    Fast ring buffer with support for dynamic-sized states.
    States are stored as individual arrays (variable length).
    All arrays live on CPU (optionally pinned). Sampling moves to the target device efficiently.
    """

    def __init__(
        self,
        capacity: int,
        state_length: int = None,  # Made optional for backward compatibility
        *,
        state_dtype: np.dtype = np.uint16,
        pin_memory: bool = True,
        device: str | torch.device | None = None,
    ):
        self.capacity = int(capacity)
        self.state_length = int(state_length) if state_length is not None else None
        self.state_dtype = state_dtype
        self.pin_memory = pin_memory

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Store states as lists to support variable lengths
        self.states = [None] * self.capacity
        self.actions = np.empty((self.capacity,), dtype=np.int16)
        self.rewards = np.empty((self.capacity,), dtype=np.float32)
        self.next_states = [None] * self.capacity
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

        # Store states as individual arrays (supports variable length)
        self.states[idx] = state.astype(self.state_dtype, copy=False)
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.next_states[idx] = next_state.astype(self.state_dtype, copy=False)
        self.dones[idx] = float(done)

        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        import random

        assert self.size >= batch_size, "Not enough samples in buffer"

        # Random indices
        idxs = random.sample(range(self.size), batch_size)

        # Collect states and next_states (variable length arrays)
        s_list = [self.states[i] for i in idxs]
        ns_list = [self.next_states[i] for i in idxs]
        
        # Find max length in this batch for padding
        max_len_s = max(len(s) for s in s_list)
        max_len_ns = max(len(ns) for ns in ns_list)
        max_len = max(max_len_s, max_len_ns)
        
        # Pad states to max length (pad with zeros)
        s_padded = np.zeros((batch_size, max_len), dtype=np.int64)
        ns_padded = np.zeros((batch_size, max_len), dtype=np.int64)
        
        for i, (s, ns) in enumerate(zip(s_list, ns_list)):
            s_padded[i, :len(s)] = s
            ns_padded[i, :len(ns)] = ns
        
        # Get scalar values
        a = self.actions[idxs]
        r = self.rewards[idxs]
        d = self.dones[idxs]

        # Move tensors to device, using pinned-memory fast path if on CUDA
        use_cuda = self.device.type == "cuda"

        # NOTE: embeddings expect Long indices
        state_t = torch.from_numpy(s_padded)
        next_state_t = torch.from_numpy(ns_padded)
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