import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import random
from collections import defaultdict

from sorting_network_env import SortingNetwork
from deepq_n import ReplayBuffer, QNetwork, TransformerQNetwork


def _to_torch_obs(obs, device):
    if isinstance(obs, torch.Tensor):
        obs_tensor = obs.to(device=device, dtype=torch.long)
    else:
        obs_tensor = torch.as_tensor(np.asarray(obs, dtype=np.int64), device=device, dtype=torch.long)
    obs_tensor = obs_tensor.flatten()
    return obs_tensor, int(obs_tensor.shape[0])


def _pad_for_storage(obs_tensor, target_length, pad_value):
    current_len = obs_tensor.shape[0]
    if current_len > target_length:
        raise ValueError(
            f"Observation length {current_len} exceeds expected length {target_length}"
        )
    if current_len == target_length:
        return obs_tensor
    pad = torch.full(
        (target_length - current_len,),
        pad_value,
        device=obs_tensor.device,
        dtype=obs_tensor.dtype,
    )
    return torch.cat([obs_tensor, pad], dim=0)


class DQNTrainer:
    def __init__(
        self,
        env: SortingNetwork,
        q_network: nn.Module,
        target_network: nn.Module,
        buffer_size: int = 200_000,
        batch_size: int = 256,
        gamma: float = 0.99,
        lr: float = 3e-4,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: int = 200_000,
        target_update_every: int = 3000,
        max_steps: int = 5_000_000,
        device="cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.env = env
        self.q = q_network.to(device)
        self.target_q = target_network.to(device)
        self.target_q.load_state_dict(self.q.state_dict())

        self.state_length = 1 << env.visible_n
        self.pad_token = self.state_length

        self.buffer = ReplayBuffer(
            capacity=buffer_size,
            state_length=self.state_length,
            state_dtype=np.int64,
            pin_memory=True,
            device=device,
        )

        self.batch_size = batch_size
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_every = target_update_every
        self.max_steps = max_steps
        self.device = device

        self.optimizer = optim.Adam(self.q.parameters(), lr=lr)

        self.global_step = 0

    # -------------------------
    #   Epsilon schedule
    # -------------------------
    def compute_epsilon(self):
        """Linear decay."""
        return self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            max(0, (self.epsilon_decay - self.global_step) / self.epsilon_decay)

    # -------------------------
    #   Select action
    # -------------------------
    def select_action(self, state, state_len):
        """Epsilon-greedy."""
        if random.random() < self.epsilon:
            return random.randint(0, self.env.num_actions - 1)

        with torch.no_grad():
            state_t = state.unsqueeze(0)
            lengths = torch.tensor([state_len], device=self.device, dtype=torch.long)
            q_values = self.q(state_t, lengths)
            return int(q_values.argmax(1).item())

    # -------------------------
    #   Single optimization step
    # -------------------------
    def train_step(self):
        if len(self.buffer) < self.batch_size:
            return  # Not enough data yet

        (
            states,
            actions,
            rewards,
            next_states,
            dones,
            state_lengths,
            next_state_lengths,
        ) = self.buffer.sample(self.batch_size)

        # Q(s, a)
        q_values = self.q(states, state_lengths)
        chosen_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)

        # Target: r + γ * max_a' Q_target(s', a') * (1 - done)
        with torch.no_grad():
            next_q = self.target_q(next_states, next_state_lengths).max(1)[0]
            target = rewards + self.gamma * next_q * (1 - dones)

        loss = nn.MSELoss()(chosen_q, target)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        return loss.item()

    # -------------------------
    #   Main Training Loop
    # -------------------------
    def train(self):
        state_raw, _ = self.env.reset()
        state, state_len = _to_torch_obs(state_raw, self.device)

        episode_steps = 0
        episode_rewards = 0
        losses = []
        reward_log = defaultdict(list)

        while self.global_step < self.max_steps:

            # update epsilon
            self.epsilon = self.compute_epsilon()

            # -------------------------
            #   choose action
            # -------------------------
            action = self.select_action(state, state_len)

            # -------------------------
            #   interact
            # -------------------------
            next_state_raw, reward, done = self.env.step(action)
            next_state, next_state_len = _to_torch_obs(next_state_raw, self.device)

            state_padded = _pad_for_storage(state, self.state_length, self.pad_token)
            next_state_padded = _pad_for_storage(next_state, self.state_length, self.pad_token)

            self.buffer.push(
                state_padded.detach().to("cpu").numpy().astype(np.int64, copy=False),
                action,
                reward,
                next_state_padded.detach().to("cpu").numpy().astype(np.int64, copy=False),
                float(done),
                state_len,
                next_state_len,
            )
            episode_rewards += reward
            episode_steps += 1

            # -------------------------
            #   optimize
            # -------------------------
            loss = self.train_step()
            if loss is not None:
                losses.append(loss)

            # -------------------------
            #   hard target update
            # -------------------------
            if self.global_step % self.target_update_every == 0:
                self.target_q.load_state_dict(self.q.state_dict())

            # -------------------------
            #   episode end
            # -------------------------
            if done:
                reward_log[self.env.visible_n].append(episode_rewards)
                # The environment itself auto-advances visible_n if solved.
                # We just reset.
                state_raw, _ = self.env.reset()
                state, state_len = _to_torch_obs(state_raw, self.device)
                episode_steps = 0
                episode_rewards = 0
            else:
                state = next_state
                state_len = next_state_len

            # progress log
            if self.global_step % 2000 == 0:
                avg_loss = np.mean(losses[-500:]) if len(losses) > 500 else np.mean(losses[-len(losses):])
                print(
                    f"[step={self.global_step}] eps={self.epsilon:.3f} "
                    f"loss={avg_loss:.4f} "
                    f"n={self.env.visible_n}"
                )

            self.global_step += 1

        print("Training finished.")
        return reward_log, losses


if __name__ == "__main__":
    env = SortingNetwork(visible_n=4)
    import math

    q = TransformerQNetwork(
        n=14,
        action_space=math.comb(14, 2),
        embed_dim=1024,
        num_heads=4,
        num_layers=6,
    )

    target_q = TransformerQNetwork(
        n=14,
        action_space=math.comb(14, 2),
        embed_dim=1024,
        num_heads=4,
        num_layers=6,
    )

    trainer = DQNTrainer(
        env=env,
        q_network=q,
        target_network=target_q,
    )

    trainer.train()