import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class AttnBackedQNetwork(nn.Module):
    """
    Attention-backed Q-network that operates on fixed-size state vectors.
    
    State: [B, 2^n] - batch of state tensors where each state represents all 2^n configurations
    """

    def __init__(
        self,
        n: int,
        action_space: int,
        embed_dim: int,
        num_heads: int,
        mlp_dim_multiplier: int = 4,
    ):
        super().__init__()
        self.n = n
        self.state_size = 2 ** n
        
        # Token space is {0, ..., 2^n - 1}
        self.embedding = nn.Embedding(2 ** n, embed_dim)

        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"

        # Learned query token
        self.q_token = nn.Parameter(torch.randn(1, 1, embed_dim))

        self.attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            batch_first=True,
        )

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, mlp_dim_multiplier * embed_dim),
            nn.GELU(),
            nn.Linear(mlp_dim_multiplier * embed_dim, embed_dim),
        )

        self.linear_proj = nn.Linear(embed_dim, action_space)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            states: LongTensor of shape [B, 2^n] - batch of state vectors

        Returns:
            Q-values: FloatTensor of shape [B, action_space]
        """
        B = states.size(0)
        
        # Embed all states: [B, 2^n, D]
        emb = self.embedding(states)
        
        # Expand learned query token for batch: [B, 1, D]
        q_token = self.q_token.expand(B, 1, -1)

        # Cross-attention: Q-token attends to state tokens
        attn_output, _ = self.attn(
            q_token,  # query: [B, 1, D]
            emb,      # key: [B, 2^n, D]
            emb,      # value: [B, 2^n, D]
        )  # -> [B, 1, D]

        attn_output = attn_output.squeeze(1)  # [B, D]

        mlp_output = self.mlp(attn_output)    # [B, D]
        action_q_values = self.linear_proj(mlp_output)  # [B, action_space]

        return action_q_values


class QNetwork(nn.Module):
    """
    Simpler Q-network that uses mean pooling over embeddings.
    """

    def __init__(self, n: int, action_space: int, embed_dim: int, num_heads: int):
        super().__init__()
        self.n = n
        self.state_size = 2 ** n
        # num_heads kept for signature compatibility; unused here.
        self.embedding = nn.Embedding(2 ** n, embed_dim)
        self.linear_proj = nn.Linear(embed_dim, action_space)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        """
        Args:
            states: LongTensor of shape [B, 2^n]

        Returns:
            Q-values: FloatTensor [B, action_space]
        """
        emb = self.embedding(states)  # [B, 2^n, D]
        pooled_mean = emb.mean(dim=1)  # [B, D]
        return self.linear_proj(pooled_mean)  # [B, action_space]


class ReplayBuffer:
    """
    Fast ring buffer for fixed-size states.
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

        # Fixed-size states stored in contiguous arrays
        self.states = np.empty((self.capacity, self.state_length), dtype=state_dtype)
        self.next_states = np.empty((self.capacity, self.state_length), dtype=state_dtype)
        self.actions = np.empty((self.capacity,), dtype=np.int16)
        self.rewards = np.empty((self.capacity,), dtype=np.float32)
        self.dones = np.empty((self.capacity,), dtype=np.float32)

        self.size = 0
        self.position = 0

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: float,
    ):
        idx = self.position

        self.states[idx] = state.astype(self.state_dtype, copy=False)
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.next_states[idx] = next_state.astype(self.state_dtype, copy=False)
        self.dones[idx] = float(done)

        self.position = (self.position + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size: int):
        """
        Returns batch on the target device:

            states:       LongTensor [B, state_length]
            actions:      LongTensor [B]
            rewards:      FloatTensor [B]
            next_states:  LongTensor [B, state_length]
            dones:        FloatTensor [B]
        """
        import random

        assert self.size >= batch_size, "Not enough samples in buffer"

        idxs = random.sample(range(self.size), batch_size)

        s = self.states[idxs]
        ns = self.next_states[idxs]
        a = self.actions[idxs]
        r = self.rewards[idxs]
        d = self.dones[idxs]

        # Convert to tensors
        s_t = torch.from_numpy(s.astype(np.int64, copy=False))
        ns_t = torch.from_numpy(ns.astype(np.int64, copy=False))
        a_t = torch.from_numpy(a.astype(np.int64, copy=False))
        r_t = torch.from_numpy(r.astype(np.float32, copy=False))
        d_t = torch.from_numpy(d.astype(np.float32, copy=False))

        use_cuda = self.device.type == "cuda"

        def move(x: torch.Tensor) -> torch.Tensor:
            if use_cuda and self.pin_memory and x.device.type == "cpu":
                return x.pin_memory().to(self.device, non_blocking=True)
            return x.to(self.device)

        return (
            move(s_t).long(),
            move(a_t).long(),
            move(r_t).float(),
            move(ns_t).long(),
            move(d_t).float(),
        )

    def __len__(self):
        return self.size
