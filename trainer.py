# Trainer.py

import os
import time
from collections import defaultdict
from typing import Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from deepq_n import QNetwork, ReplayBuffer
from sorting_network_env import SortingNetwork

def to_torch_obs(obs, device):
    """
    Convert observation to torch.long (embedding indices) on the given device.
    """
    if isinstance(obs, torch.Tensor):
        return obs.to(device=device, dtype=torch.long)

    obs_np = np.asarray(obs, dtype=np.int64)
    return torch.as_tensor(obs_np, device=device, dtype=torch.long)


@torch.no_grad()
def _select_action(qnet: nn.Module, obs: torch.Tensor, epsilon: float, action_space_n: int) -> Tuple[int, float]:
    """
    Epsilon-greedy action selection. Returns (action, max_q_for_logging).
    """
    if np.random.rand() < epsilon:
        return np.random.randint(action_space_n), float("nan")
    q_values = qnet(obs.unsqueeze(0))          # [1, A]
    max_q, action = torch.max(q_values, dim=1) # both [1]
    return int(action.item()), float(max_q.item())


def _update_q_net(
    qnet: nn.Module,
    target_qnet: nn.Module,
    batch,
    optimizer: optim.Optimizer,
    gamma: float,
) -> float:
    """
    One Double-DQN update step.
    """
    states, actions, rewards, next_states, dones = batch  # shapes: [B, 2^n], [B], [B], [B, 2^n], [B]

    # Current Q(s,a)
    q_values = qnet(states)                              # [B, A]
    current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)  # [B]

    # Target Double DQN
    with torch.no_grad():
        next_q_values = qnet(next_states)                # online net for argmax
        next_actions = next_q_values.argmax(dim=1)       # [B]
        next_target_q_values = target_qnet(next_states)  # target net for value
        next_target = next_target_q_values.gather(1, next_actions.unsqueeze(1)).squeeze(1)  # [B]
        target = rewards + gamma * next_target * (1.0 - dones)

    loss = nn.functional.smooth_l1_loss(current_q, target)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(qnet.parameters(), max_norm=10.0)
    optimizer.step()

    return float(loss.item())


def train_dqn(
    env: SortingNetwork,
    qnet: nn.Module,
    target_qnet: nn.Module,
    num_episodes: int = 1000,
    max_steps_per_episode: int = 200,
    batch_size: int = 64,
    gamma: float = 0.99,
    lr: float = 1e-4,
    buffer_capacity: int = 100000,
    start_epsilon: float = 1.0,
    end_epsilon: float = 0.01,
    epsilon_decay_steps: int = 50000,
    target_update_freq: int = 1000,
    device: str | torch.device | None = None,
    save_freq: int = 1000,
    checkpoint_path: str = "checkpoints",
    diagnostics: bool = True,
    min_buffer_size: int = 0,
):
    # ---- Setup ----
    timings = defaultdict(float)
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    os.makedirs(checkpoint_path, exist_ok=True)

    qnet = qnet.to(device)
    target_qnet = target_qnet.to(device)
    qnet.train()
    target_qnet.eval()

    optimizer = optim.Adam(qnet.parameters(), lr=lr)

    # Compact dtype based on n (to shrink buffer size): indices are in [0, 2^n-1]
    n = getattr(env, "num_inputs", None)
    if n is None:
        raise ValueError("Environment must expose num_inputs.")
    if n <= 16:
        state_dtype = np.uint16
    elif n <= 32:
        state_dtype = np.uint32
    else:
        state_dtype = np.int64

    if min_buffer_size <= 0:
        min_buffer_size = max(batch_size * 20, 2048)  # practical warmup without exploding RAM

    replay_buffer = ReplayBuffer(
        capacity=buffer_capacity,
        state_length=env.n_states,
        state_dtype=state_dtype,
        pin_memory=True,
        device=device,
    )

    epsilon = float(start_epsilon)
    epsilon_decay = (start_epsilon - end_epsilon) / max(1, epsilon_decay_steps)

    global_step = 0
    all_rewards: List[float] = []
    all_losses: List[float] = []
    all_q_values: List[float] = []
    all_steps: List[int] = []

    # ---- Training loop ----
    for episode in range(num_episodes):
        episode_start = time.time()
        obs_raw, _ = env.reset()
        obs = to_torch_obs(obs_raw, device)

        done = False
        ep_reward = 0.0
        steps = 0

        while not done and steps < max_steps_per_episode:
            step_start = time.time()
            steps += 1
            global_step += 1

            # Action selection
            a_sel_t0 = time.time()
            action, max_q = _select_action(qnet, obs, epsilon, env.action_space.n)
            if not np.isnan(max_q):
                all_q_values.append(max_q)
            timings["action_selection"] += time.time() - a_sel_t0

            # Epsilon schedule (linear)
            if epsilon > end_epsilon:
                epsilon = max(end_epsilon, epsilon - epsilon_decay)

            # Step environment (already torch.long on correct device)
            env_t0 = time.time()
            next_obs_raw, reward, done = env.step(action)
            timings["env_step"] += time.time() - env_t0

            # Convert obs for NN (ensures dtype/device)
            next_obs = to_torch_obs(next_obs_raw, device)

            # Store transition (move states to CPU compactly)
            rb_t0 = time.time()
            # Non-blocking device→host copy; cast compact dtype
            obs_np = obs.detach().to("cpu", non_blocking=True).numpy().astype(state_dtype, copy=False)
            next_obs_np = next_obs.detach().to("cpu", non_blocking=True).numpy().astype(state_dtype, copy=False)
            done_flag = float(done or (steps >= max_steps_per_episode))
            replay_buffer.push(obs_np, action, reward, next_obs_np, done_flag)
            timings["replay_push"] += time.time() - rb_t0

            obs = next_obs
            ep_reward += float(reward)

            # Learn
            if len(replay_buffer) >= max(batch_size, min_buffer_size):
                learn_t0 = time.time()
                batch = replay_buffer.sample(batch_size)
                loss = _update_q_net(qnet, target_qnet, batch, optimizer, gamma)
                # keep logging manageable
                if len(all_losses) < 1000 or global_step % 100 == 0:
                    all_losses.append(loss)
                timings["learning"] += time.time() - learn_t0

            # Sync target
            if global_step % target_update_freq == 0:
                tgt_t0 = time.time()
                target_qnet.load_state_dict(qnet.state_dict())
                timings["target_update"] += time.time() - tgt_t0

            timings["step_total"] += time.time() - step_start

        timings["episode_total"] += time.time() - episode_start
        all_rewards.append(ep_reward)
        all_steps.append(steps)

        # ---- Logging ----
        if (episode + 1) % 10 == 0:
            avg_reward_10 = np.mean(all_rewards[-10:])
            avg_loss = np.mean(all_losses[-100:]) if all_losses else 0.0
            avg_q = np.mean(all_q_values[-100:]) if all_q_values else 0.0
            avg_steps_10 = int(np.mean(all_steps[-10:])) if all_steps else 0

            print(f"Episode {episode + 1}/{num_episodes}:")
            print(f"  Avg reward (last 10): {avg_reward_10:.3f}")
            print(f"  Avg loss (last 100): {avg_loss:.4f}")
            print(f"  Avg Q-value (last 100): {avg_q:.3f}")
            print(f"  Avg steps (last 10): {avg_steps_10}")
            print(f"  Epsilon: {epsilon:.3f}")
            print(f"  Best found: {env.best_found} comparators")
            print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")

            print("\nTiming Statistics (seconds, cumulative):")
            total_time = timings["episode_total"]
            for key, value in sorted(timings.items()):
                frac = 100 * value / total_time if total_time > 0 else 0.0
                print(f"  {key}: {value:.3f} ({frac:.1f}%)")
            print()

        # ---- Checkpointing ----
        if (episode + 1) % save_freq == 0:
            checkpoint = {
                "episode": episode + 1,
                "qnet_state_dict": qnet.state_dict(),
                "target_qnet_state_dict": target_qnet.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "epsilon": epsilon,
                "global_step": global_step,
                "all_rewards": all_rewards,
                "best_found": env.best_found,
                "best_actions": env.best_actions,
                "all_steps": all_steps,
                "n": env.num_inputs,
            }
            checkpoint_file = os.path.join(checkpoint_path, f"checkpoint_ep{episode + 1}.pt")
            torch.save(checkpoint, checkpoint_file)
            print(f"💾 Saved checkpoint to {checkpoint_file}")

        # ---- Early stopping ----
        if env.best_known is not None and env.best_found <= env.best_known:
            print(
                f"\n🎉 Found optimal or better solution! "
                f"{env.best_found} <= {env.best_known}"
            )
            print(f"Stopping early at episode {episode + 1}")
            break

    return all_rewards, all_losses, all_q_values


if __name__ == "__main__":
    import cProfile
    import pstats

    profiler = cProfile.Profile()
    profiler.enable()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    n = 6
    best_known = 12 # known optimal for n=4

    # Torch env (GPU-friendly). You can tweak dense_reward/penalties if desired.
    env = SortingNetwork(
        num_inputs=n,
        best_known=best_known,
        device=device,
        dense_reward=True,
        terminal_reward=5.0,
        step_penalty=0.005,
        verbose=True,
    )

    qnet = QNetwork(n, env.action_space.n).to(device)
    target_qnet = QNetwork(n, env.action_space.n).to(device)
    target_qnet.load_state_dict(qnet.state_dict())

    max_steps = 512  # generous for small n; increase if needed

    rewards_history, losses_history, q_values_history = train_dqn(
        env,
        qnet,
        target_qnet,
        num_episodes=200000,
        max_steps_per_episode=max_steps,
        batch_size=256,
        gamma=0.99,
        lr=3e-4,
        buffer_capacity=200000,          # with compact dtype, this stays reasonable
        start_epsilon=1.0,
        end_epsilon=0.01,
        epsilon_decay_steps=200000,       # linear decay over many steps
        target_update_freq=1000,          # steps
        device=device,
        save_freq=1000,
        checkpoint_path="checkpoints",
        min_buffer_size=8192,             # warmup
    )

    print("\n" + "=" * 50)
    print("Training completed!")
    print("=" * 50)
    print(f"Best discovered comparator count: {env.best_found}")
    print(f"Target (best known): {best_known}")
    if env.best_found <= best_known:
        print("✓ SUCCESS: Found optimal or better solution!")
    else:
        print(f"✗ Gap: {env.best_found - best_known} comparators from optimal")
    print(f"\nBest actions sequence ({len(env.best_actions)} comparators):")
    for i, (a, b) in enumerate(env.best_actions, 1):
        print(f"  {i}. Compare-swap({a}, {b})")

    final_checkpoint = {
        "qnet_state_dict": qnet.state_dict(),
        "target_qnet_state_dict": target_qnet.state_dict(),
        "best_found": env.best_found,
        "best_actions": env.best_actions,
        "rewards_history": rewards_history,
        "n": n,
    }
    os.makedirs("checkpoints", exist_ok=True)
    torch.save(final_checkpoint, "checkpoints/final_model.pt")
    print("\nFinal model saved to checkpoints/final_model.pt")

    profiler.disable()
    stats = pstats.Stats(profiler).sort_stats("cumulative")
    stats.print_stats(30)