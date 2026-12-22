import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import random
from collections.abc import Sequence


class TransformerQNetwork(nn.Module):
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
        num_layers: int = 4,
    ):
        super().__init__()
        self.n = n
        self.state_size = 2 ** n
        self.pad_token = self.state_size
        
        # Token space is {0, ..., 2^n - 1}
        self.embedding = nn.Embedding(self.state_size + 1, embed_dim, padding_idx=self.pad_token)

        self.transformer_encoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(d_model=embed_dim, nhead=num_heads, batch_first=True),
            num_layers=num_layers,
        )

        self.linear_proj = nn.Linear(embed_dim, action_space)

    def forward(self, states: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            states: LongTensor of shape [B, L]
            lengths: LongTensor of shape [B], number of valid tokens per state

        Returns:
            Q-values: FloatTensor of shape [B, action_space]
        """
        if states.dim() == 1:
            states = states.unsqueeze(0)
        batch_size, max_len = states.shape
        if lengths is None:
            lengths = torch.full(
                (batch_size,),
                max_len,
                device=states.device,
                dtype=torch.long,
            )
        else:
            lengths = lengths.to(device=states.device, dtype=torch.long)

        emb = self.embedding(states)
        key_padding_mask = (
            torch.arange(max_len, device=states.device)
            .unsqueeze(0)
            .expand(batch_size, -1)
            >= lengths.unsqueeze(1)
        )

        transformer_output = self.transformer_encoder(
            emb,
            src_key_padding_mask=key_padding_mask,
        )

        masked_output = transformer_output.masked_fill(
            key_padding_mask.unsqueeze(-1),
            0.0,
        )
        denom = lengths.clamp(min=1).unsqueeze(-1).to(masked_output.dtype)
        pooled = masked_output.sum(dim=1) / denom

        return self.linear_proj(pooled)  # [B, action_space]

class AttentionQNetwork(nn.Module):
    def __init__(self, n: int, action_space: int, embed_dim: int, num_heads: int):
        super().__init__()
        self.n = n
        self.state_size = 2 ** n
        self.pad_token = self.state_size
        self.num_heads = num_heads

        self.embedding = nn.Embedding(self.state_size + 1, embed_dim, padding_idx=self.pad_token)
        self.K = nn.Linear(embed_dim, embed_dim)
        self.V = nn.Linear(embed_dim, embed_dim)
        self.q_vector = nn.Parameter(torch.randn(embed_dim))

        self.attention_head = nn.MultiheadAttention(
            embed_dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.linear_proj = nn.Linear(embed_dim, action_space)

    def forward(self, states: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if states.dim() == 1:
            states = states.unsqueeze(0)
        batch_size, max_len = states.shape
        if lengths is None:
            lengths = torch.full(
                (batch_size,),
                max_len,
                device=states.device,
                dtype=torch.long,
            )
        else:
            lengths = lengths.to(device=states.device, dtype=torch.long)

        emb = self.embedding(states)
        key_padding_mask = (
            torch.arange(max_len, device=states.device)
            .unsqueeze(0)
            .expand(batch_size, -1)
            >= lengths.unsqueeze(1)
        )

        q_vector = (
            self.q_vector.unsqueeze(0)
            .unsqueeze(0)
            .expand(batch_size, 1, -1)
        )

        k = self.K(emb)
        v = self.V(emb)

        attention_output, _ = self.attention_head(
            query=q_vector,
            key=k,
            value=v,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        return self.linear_proj(attention_output.squeeze(1))


class QNetwork(nn.Module):
    """
    Simpler Q-network that uses mean pooling over embeddings.
    """

    def __init__(self, n: int, action_space: int, embed_dim: int):
        super().__init__()
        self.n = n
        self.state_size = 2 ** n
        self.pad_token = self.state_size
        self.embedding = nn.Embedding(self.state_size + 1, embed_dim, padding_idx=self.pad_token)
        self.linear_proj = nn.Linear(embed_dim, action_space)

    def forward(self, states: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            states: LongTensor of shape [B, L]
            lengths: LongTensor [B]

        Returns:
            Q-values: FloatTensor [B, action_space]
        """
        if states.dim() == 1:
            states = states.unsqueeze(0)
        batch_size, max_len = states.shape
        if lengths is None:
            lengths = torch.full(
                (batch_size,),
                max_len,
                device=states.device,
                dtype=torch.long,
            )
        else:
            lengths = lengths.to(device=states.device, dtype=torch.long)

        emb = self.embedding(states)  # [B, L, D]
        mask = (
            torch.arange(max_len, device=states.device)
            .unsqueeze(0)
            .expand(batch_size, -1)
            < lengths.unsqueeze(1)
        ).unsqueeze(-1)
        masked_emb = emb * mask
        denom = lengths.clamp(min=1).unsqueeze(-1).to(masked_emb.dtype)
        pooled_mean = masked_emb.sum(dim=1) / denom  # [B, D]
        return self.linear_proj(pooled_mean)  # [B, action_space]

class MLPQNetwork(nn.Module):
    """
    Mean-pooled embedding encoder followed by configurable MLP stack before
    projecting to action logits.
    """

    def __init__(
        self,
        n: int,
        action_space: int,
        embed_dim: int,
        *,
        mlp_layers: int = 2,
        hidden_dims: Sequence[int] | None = None,
        activation: type[nn.Module] = nn.ReLU,
    ):
        super().__init__()
        if mlp_layers < 0:
            raise ValueError("mlp_layers must be non-negative.")
        self.n = n
        self.state_size = 2 ** n
        self.pad_token = self.state_size
        self.embedding = nn.Embedding(self.state_size + 1, embed_dim, padding_idx=self.pad_token)

        if hidden_dims is None:
            hidden_dims = [embed_dim] * mlp_layers
        else:
            hidden_dims = list(hidden_dims)
            if mlp_layers and mlp_layers != len(hidden_dims):
                raise ValueError(
                    "When hidden_dims is provided its length must match mlp_layers."
                )
            mlp_layers = len(hidden_dims)

        mlp = []
        in_dim = embed_dim
        for width in hidden_dims:
            mlp.append(nn.Linear(in_dim, width))
            mlp.append(activation())
            in_dim = width
        self.mlp = nn.Sequential(*mlp) if mlp else nn.Identity()
        self.linear_proj = nn.Linear(in_dim, action_space)

    def forward(self, states: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if states.dim() == 1:
            states = states.unsqueeze(0)
        batch_size, max_len = states.shape
        if lengths is None:
            lengths = torch.full(
                (batch_size,),
                max_len,
                device=states.device,
                dtype=torch.long,
            )
        else:
            lengths = lengths.to(device=states.device, dtype=torch.long)

        emb = self.embedding(states)  # [B, L, D]
        mask = (
            torch.arange(max_len, device=states.device)
            .unsqueeze(0)
            .expand(batch_size, -1)
            < lengths.unsqueeze(1)
        ).unsqueeze(-1)
        masked_emb = emb * mask
        denom = lengths.clamp(min=1).unsqueeze(-1).to(masked_emb.dtype)
        pooled_mean = masked_emb.sum(dim=1) / denom  # [B, D]
        features = self.mlp(pooled_mean)
        return self.linear_proj(features)

    # Faster forward pass for unique states
    def forward_slow(self, states: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        """
        states: LongTensor [B, L] containing unique token IDs (no padding needed)
        lengths: LongTensor [B] -> optional if L is constant for all examples
        """

        # states is [B, L], tokens are unique per row
        B, L = states.shape

        # Pull out the embedding matrix: [V, D]
        W = self.embedding.weight  # (state_size+1, embed_dim)

        # Directly gather embeddings: gives [B, L, D]
        # BUT we do NOT keep the big tensor — we sum immediately
        pooled = W[states].sum(dim=1)  # → [B, D]

        # Normalize to mean embedding
        if lengths is None:
            pooled = pooled / L
        else:
            pooled = pooled / lengths.unsqueeze(1)

        # MLP + final projection
        features = self.mlp(pooled)      # [B, hidden]
        return self.linear_proj(features)  # [B, action_space]


class PartialMLPQNetwork(nn.Module):
    """
    Mean-pooled embedding encoder followed by configurable MLP stack before
    projecting to action logits.
    """

    def __init__(
        self,
        state_space: int,
        action_space: int,
        embed_dim: int,
        *,
        mlp_layers: int = 2,
        hidden_dims: Sequence[int] | None = None,
        activation: type[nn.Module] = nn.ReLU,
    ):
        super().__init__()
        if mlp_layers < 0:
            raise ValueError("mlp_layers must be non-negative.")
        self.state_size = state_space
        self.pad_token = self.state_size
        self.embedding = nn.Embedding(self.state_size + 1, embed_dim, padding_idx=self.pad_token)

        if hidden_dims is None:
            hidden_dims = [embed_dim] * mlp_layers
        else:
            hidden_dims = list(hidden_dims)
            if mlp_layers and mlp_layers != len(hidden_dims):
                raise ValueError(
                    "When hidden_dims is provided its length must match mlp_layers."
                )
            mlp_layers = len(hidden_dims)

        mlp = []
        in_dim = embed_dim
        for width in hidden_dims:
            mlp.append(nn.Linear(in_dim, width))
            mlp.append(activation())
            in_dim = width
        self.mlp = nn.Sequential(*mlp) if mlp else nn.Identity()
        self.linear_proj = nn.Linear(in_dim, action_space)

    def forward(self, states: torch.Tensor, lengths: torch.Tensor | None = None) -> torch.Tensor:
        if states.dim() == 1:
            states = states.unsqueeze(0)
        batch_size, max_len = states.shape
        if lengths is None:
            lengths = torch.full(
                (batch_size,),
                max_len,
                device=states.device,
                dtype=torch.long,
            )
        else:
            lengths = lengths.to(device=states.device, dtype=torch.long)

        emb = self.embedding(states)  # [B, L, D]
        mask = (
            torch.arange(max_len, device=states.device)
            .unsqueeze(0)
            .expand(batch_size, -1)
            < lengths.unsqueeze(1)
        ).unsqueeze(-1)
        masked_emb = emb * mask
        denom = lengths.clamp(min=1).unsqueeze(-1).to(masked_emb.dtype)
        pooled_mean = masked_emb.sum(dim=1) / denom  # [B, D]
        features = self.mlp(pooled_mean)
        return self.linear_proj(features)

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
        pad_value: int | None = None,
    ):
        self.capacity = int(capacity)
        self.state_length = int(state_length)
        self.state_dtype = state_dtype
        self.pin_memory = pin_memory
        self.pad_value = int(0 if pad_value is None else pad_value)

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)

        # Fixed-size states stored in contiguous arrays
        self.states = np.empty((self.capacity, self.state_length), dtype=state_dtype)
        self.next_states = np.empty((self.capacity, self.state_length), dtype=state_dtype)
        self.actions = np.empty((self.capacity,), dtype=np.int16)
        self.rewards = np.empty((self.capacity,), dtype=np.float32)
        self.dones = np.empty((self.capacity,), dtype=np.float32)
        self.state_lengths = np.zeros((self.capacity,), dtype=np.int32)
        self.next_state_lengths = np.zeros((self.capacity,), dtype=np.int32)

        self.size = 0
        self.position = 0

    def push(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: float,
        state_length: int | None = None,
        next_state_length: int | None = None,
    ):
        idx = self.position

        state = np.asarray(state)
        next_state = np.asarray(next_state)
        if state_length is None:
            state_length = int(np.count_nonzero(state != self.pad_value))
        if next_state_length is None:
            next_state_length = int(np.count_nonzero(next_state != self.pad_value))

        if state.shape[0] > self.state_length or next_state.shape[0] > self.state_length:
            raise ValueError("State length exceeds configured maximum length.")

        if state.shape[0] < self.state_length:
            state = np.pad(
                state,
                (0, self.state_length - state.shape[0]),
                "constant",
                constant_values=self.pad_value,
            )
        if next_state.shape[0] < self.state_length:
            next_state = np.pad(
                next_state,
                (0, self.state_length - next_state.shape[0]),
                "constant",
                constant_values=self.pad_value,
            )

        self.states[idx] = state.astype(self.state_dtype, copy=False)
        self.actions[idx] = int(action)
        self.rewards[idx] = float(reward)
        self.next_states[idx] = next_state.astype(self.state_dtype, copy=False)
        self.dones[idx] = float(done)
        self.state_lengths[idx] = int(state_length)
        self.next_state_lengths[idx] = int(next_state_length)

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

        assert self.size >= batch_size, "Not enough samples in buffer"

        idxs = random.sample(range(self.size), batch_size)

        s = self.states[idxs]
        ns = self.next_states[idxs]
        a = self.actions[idxs]
        r = self.rewards[idxs]
        d = self.dones[idxs]
        s_lengths = self.state_lengths[idxs]
        ns_lengths = self.next_state_lengths[idxs]

        max_s_len = int(max(1, np.max(s_lengths)))
        max_ns_len = int(max(1, np.max(ns_lengths)))

        s = np.ascontiguousarray(s[:, :max_s_len])
        ns = np.ascontiguousarray(ns[:, :max_ns_len])
        s_lengths = np.minimum(s_lengths, max_s_len)
        ns_lengths = np.minimum(ns_lengths, max_ns_len)

        # Convert to tensors
        s_t = torch.from_numpy(s.astype(np.int64, copy=False))
        ns_t = torch.from_numpy(ns.astype(np.int64, copy=False))
        a_t = torch.from_numpy(a.astype(np.int64, copy=False))
        r_t = torch.from_numpy(r.astype(np.float32, copy=False))
        d_t = torch.from_numpy(d.astype(np.float32, copy=False))
        s_len_t = torch.from_numpy(s_lengths.astype(np.int64, copy=False))
        ns_len_t = torch.from_numpy(ns_lengths.astype(np.int64, copy=False))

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
            move(s_len_t).long(),
            move(ns_len_t).long(),
        )

    def __len__(self):
        return self.size
