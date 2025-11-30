# Trainer.py

import os
import time
from collections import defaultdict
from typing import Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from deepq_n import MLPQNetwork, PartialMLPQNetwork, QNetwork, ReplayBuffer, AttentionQNetwork
from partial_sorting_network_env import PartialSortingNetwork
from sorting_network_env import SortingNetwork

def to_torch_obs(obs, device):
    """
    Convert observation to torch.long tensor on the given device and return its length.
    """
    if isinstance(obs, torch.Tensor):
        obs_tensor = obs.to(device=device, dtype=torch.long)
    else:
        obs_np = np.asarray(obs, dtype=np.int64)
        obs_tensor = torch.as_tensor(obs_np, device=device, dtype=torch.long)

    obs_tensor = obs_tensor.flatten()
    return obs_tensor, int(obs_tensor.shape[0])


def pad_observation(obs: torch.Tensor, target_length: int, pad_value: int) -> torch.Tensor:
    current_len = obs.shape[0]
    if current_len > target_length:
        raise ValueError(
            f"Observation length {current_len} exceeds expected length {target_length}."
        )
    if current_len == target_length:
        return obs
    pad = torch.full(
        (target_length - current_len,),
        pad_value,
        device=obs.device,
        dtype=obs.dtype,
    )
    return torch.cat([obs, pad], dim=0)

action_dict = {}


@torch.no_grad()
def _select_action(
    qnet: nn.Module,
    obs: torch.Tensor,
    obs_len: int,
    epsilon: float,
    action_space_n: int,
) -> Tuple[int, float]:
    """
    Epsilon-greedy action selection. Returns (action, max_q_for_logging).
    """
    if np.random.rand() < epsilon:
        return np.random.randint(action_space_n), float("nan")
    
    obs_batch = obs.unsqueeze(0)
    lengths = torch.tensor([obs_len], device=obs.device, dtype=torch.long)
    
    q_values = qnet(obs_batch, lengths)  # [1, action_space]
    max_q, action = torch.max(q_values, dim=1) 
    if action.item() not in action_dict:
        action_dict[action.item()] = 0
    action_dict[action.item()] += 1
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
    (
        states,
        actions,
        rewards,
        next_states,
        dones,
        state_lengths,
        next_state_lengths,
    ) = batch

    q_values = qnet(states, state_lengths)  # [B, action_space]
    current_q = q_values.gather(1, actions.unsqueeze(1)).squeeze(1)  # [B]

    with torch.no_grad():
        next_q_values = qnet(next_states, next_state_lengths)  # [B, action_space]
        next_actions = next_q_values.argmax(dim=1)  # [B]
        next_target_q_values = target_qnet(next_states, next_state_lengths)  # [B, action_space]
        next_target = next_target_q_values.gather(1, next_actions.unsqueeze(1)).squeeze(1)  # [B]
        target = rewards + gamma * next_target * (1.0 - dones)

    loss = nn.functional.smooth_l1_loss(current_q, target)

    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(qnet.parameters(), max_norm=10.0)
    optimizer.step()

    return float(loss.item())


def train_dqn(
    n: int,
    env: SortingNetwork,
    qnet: nn.Module,
    target_qnet: nn.Module,
    num_episodes: int = 1000,
    max_steps_per_episode: int = 256,
    batch_size: int = 16,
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
    min_buffer_size: int = 0,
):
    # ---- Setup ----
    # Track timing for current reporting period (resets every 10 episodes)
    timings = defaultdict(float)
    timing_counts = defaultdict(int)  # Count operations for averaging
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device)

    os.makedirs(checkpoint_path, exist_ok=True)

    qnet = qnet.to(device)
    target_qnet = target_qnet.to(device)
    qnet.train()
    target_qnet.eval()

    optimizer = optim.Adam(qnet.parameters(), lr=lr)

    state_dtype = np.uint16
    state_length = env.state_size
    pad_token = state_length

    replay_buffer = ReplayBuffer(
        capacity=buffer_capacity,
        state_length=state_length,
        state_dtype=state_dtype,
        pad_value=pad_token,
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

    # # Track progress for plateau-based epsilon boosts
    # last_best = float("inf")
    # last_improve_ep = -1
    # plateau_patience_episodes = 6000
    # plateau_epsilon = 0.3

    # ---- Training loop ----
    for episode in range(num_episodes):
        episode_start = time.time()
        
        # Time env reset
        reset_t0 = time.time()
        obs_raw, _ = env.reset()
        obs, obs_len = to_torch_obs(obs_raw, device)
        timings["env_reset"] += time.time() - reset_t0
        timing_counts["env_reset"] += 1

        # # -------------------------
        # #   Plateau-based epsilon bump
        # # -------------------------
        # # If best_found has improved since last episode, record it
        # if env.best_found < last_best:
        #     last_best = env.best_found
        #     last_improve_ep = episode

        # # If we've seen at least one finite best and it hasn't improved for a
        # # while, briefly increase epsilon to encourage fresh exploration.
        # if last_best < float("inf") and (episode - last_improve_ep) > plateau_patience_episodes:
        #     if epsilon < plateau_epsilon:
        #         print(
        #             f"Plateau detected: no improvement in best_found for "
        #             f"{plateau_patience_episodes} episodes "
        #             f"(current best={env.best_found}). "
        #             f"Bumping epsilon from {epsilon:.3f} to {plateau_epsilon:.3f}"
        #         )
        #     epsilon = max(epsilon, plateau_epsilon)
        ep_reward = 0.0
        steps = 0

        assumed_n = env.visible_n

        while steps < max_steps_per_episode:
            if env.visible_n > assumed_n:
                assumed_n = env.visible_n
                epsilon = start_epsilon
                print(f"Resetting epsilon to {epsilon} for n={assumed_n}")

            steps += 1
            global_step += 1

            # Action selection
            a_sel_t0 = time.time()
            action, max_q = _select_action(qnet, obs, obs_len, epsilon, env.action_space.n)
            if not np.isnan(max_q):
                all_q_values.append(max_q)
            timings["action_selection"] += time.time() - a_sel_t0
            timing_counts["action_selection"] += 1

            # Epsilon schedule (linear)
            if epsilon > end_epsilon:
                epsilon = max(end_epsilon, epsilon - epsilon_decay)

            # Step environment
            env_t0 = time.time()
            next_obs_raw, reward, done = env.step(action)
            timings["env_step"] += time.time() - env_t0
            timing_counts["env_step"] += 1

            # Convert obs for NN (ensures dtype/device)
            conv_t0 = time.time()
            next_obs, next_obs_len = to_torch_obs(next_obs_raw, device)
            timings["obs_conversion"] += time.time() - conv_t0
            timing_counts["obs_conversion"] += 1

            # Store transition (move states to CPU compactly)
            rb_t0 = time.time()
            obs_padded = pad_observation(obs, state_length, pad_token)
            next_obs_padded = pad_observation(next_obs, state_length, pad_token)
            obs_np = obs_padded.detach().to("cpu", non_blocking=True).numpy().astype(state_dtype, copy=False)
            next_obs_np = next_obs_padded.detach().to("cpu", non_blocking=True).numpy().astype(state_dtype, copy=False)
            done_flag = float(done or (steps >= max_steps_per_episode))
            replay_buffer.push(
                obs_np,
                action,
                reward,
                next_obs_np,
                done_flag,
                obs_len,
                next_obs_len,
            )
            timings["replay_push"] += time.time() - rb_t0
            timing_counts["replay_push"] += 1

            obs = next_obs
            obs_len = next_obs_len
            ep_reward += float(reward)

            # Learn
            if len(replay_buffer) >= max(batch_size, min_buffer_size):
                learn_t0 = time.time()
                batch = replay_buffer.sample(batch_size)
                timings["replay_sample"] += time.time() - learn_t0
                timing_counts["replay_sample"] += 1
                
                update_t0 = time.time()
                loss = _update_q_net(qnet, target_qnet, batch, optimizer, gamma)
                timings["q_update"] += time.time() - update_t0
                timing_counts["q_update"] += 1
                
                # keep logging manageable
                if len(all_losses) < 1000 or global_step % 100 == 0:
                    all_losses.append(loss)

            # Sync target
            if global_step % target_update_freq == 0:
                tgt_t0 = time.time()
                target_qnet.load_state_dict(qnet.state_dict())
                timings["target_update"] += time.time() - tgt_t0
                timing_counts["target_update"] += 1

            if done:
                break

        episode_time = time.time() - episode_start
        timings["episode_total"] += episode_time
        all_rewards.append(ep_reward)
        all_steps.append(steps)

        # ---- Logging ----
        if (episode + 1) % 10 == 0:
            avg_reward_10 = np.mean(all_rewards[-10:])
            avg_loss = np.mean(all_losses[-100:]) if all_losses else 0.0
            avg_q = np.mean(all_q_values[-100:]) if all_q_values else 0.0
            avg_steps_10 = int(np.mean(all_steps[-10:])) if all_steps else 0

            print(f"\n{'='*70}")
            print(f"Episode {episode + 1}/{num_episodes}")
            print(f"{'='*70}")
            print(f"  Avg reward (last 10 eps):  {avg_reward_10:>8.3f}")
            print(f"  Avg loss (last 100):       {avg_loss:>8.4f}")
            print(f"  Avg Q-value (last 100):    {avg_q:>8.3f}")
            print(f"  Avg steps (last 10 eps):   {avg_steps_10:>8d}")
            print(f"  Epsilon:                   {epsilon:>8.3f}")
            print(f"  Best found:                {env.best_found} comparators")
            print(f"  Learning rate:             {optimizer.param_groups[0]['lr']:>8.6f}")
            print(f"  Action distribution:        {action_dict}")

            # Calculate timing statistics for the last 10 episodes
            total_time = timings["episode_total"]
            if total_time > 0:
                print(f"\n{'-'*70}")
                print(f"Timing Statistics (last 10 episodes)")
                print(f"{'-'*70}")
                print(f"{'Operation':<25} {'Total (s)':>10} {'Per Call (ms)':>14} {'%':>6} {'Calls':>8}")
                print(f"{'-'*70}")
                
                # Calculate component times (exclude episode_total from components)
                component_keys = [k for k in sorted(timings.keys()) if k != "episode_total"]
                component_total = sum(timings[k] for k in component_keys)
                
                # Show individual components
                for key in component_keys:
                    value = timings[key]
                    count = timing_counts[key]
                    avg_ms = (value / count * 1000) if count > 0 else 0.0
                    pct = (value / total_time * 100) if total_time > 0 else 0.0
                    print(f"{key:<25} {value:>10.3f} {avg_ms:>14.3f} {pct:>6.1f} {count:>8}")
                
                # Show overhead (time not accounted for)
                overhead = total_time - component_total
                overhead_pct = (overhead / total_time * 100) if total_time > 0 else 0.0
                print(f"{'-'*70}")
                print(f"{'other/overhead':<25} {overhead:>10.3f} {'':>14} {overhead_pct:>6.1f}")
                print(f"{'TOTAL':<25} {total_time:>10.3f} {'':>14} {100.0:>6.1f}")
                
                # Performance metrics
                steps_total = sum(all_steps[-10:])
                if steps_total > 0:
                    print(f"\n{'-'*70}")
                    print(f"Performance Metrics")
                    print(f"{'-'*70}")
                    print(f"  Time per episode:          {total_time/10:>8.3f} s")
                    print(f"  Time per step:             {(total_time/steps_total)*1000:>8.3f} ms")
                    print(f"  Steps per second:          {steps_total/total_time:>8.1f}")
                    
                    # Estimate how long training will take
                    episodes_remaining = num_episodes - (episode + 1)
                    if episodes_remaining > 0:
                        eta_seconds = (total_time / 10) * episodes_remaining
                        eta_hours = eta_seconds / 3600
                        eta_mins = (eta_seconds % 3600) / 60
                        print(f"  Estimated time remaining:  {int(eta_hours)}h {int(eta_mins)}m")
                
            print(f"{'='*70}\n")
            
            # Reset timings for next reporting period
            timings.clear()
            timing_counts.clear()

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
                "assumed_n": assumed_n,
            }
            checkpoint_file = os.path.join(checkpoint_path, f"checkpoint_ep{episode + 1}.pt")
            torch.save(checkpoint, checkpoint_file)
            print(f"💾 Saved checkpoint to {checkpoint_file}")

    return all_rewards, all_losses, all_q_values


if __name__ == "__main__":
    import cProfile
    import pstats
    import math

    profiler = cProfile.Profile()
    profiler.enable()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    # n = 14
    # env = SortingNetwork(visible_n=12, move_on_factor={12: 1.5, 13: 1.5, 14: 1.0}, dense_reward=True)
    n=14
    env = SortingNetwork(visible_n=n, dense_reward=False, move_on_factor=1.0)

    qnet = MLPQNetwork(n=n, action_space=math.comb(n, 2), embed_dim=512).to(device)
    target_qnet = MLPQNetwork(n=n, action_space=math.comb(n, 2), embed_dim=512).to(device)
    target_qnet.load_state_dict(qnet.state_dict())

    max_steps = 512

    rewards_history, losses_history, q_values_history = train_dqn(
        n,
        env,
        qnet,
        target_qnet,
        num_episodes=200_000,
        max_steps_per_episode=max_steps,
        batch_size=32,
        gamma=0.99,
        lr=3e-5,
        buffer_capacity=200_000,
        start_epsilon=1.0,
        end_epsilon=0.01,
        epsilon_decay_steps=20_000_000,
        target_update_freq=100,
        device=device,
        save_freq=1000,
        checkpoint_path="checkpoints",
        min_buffer_size=20_000,
    )

    print("\n" + "=" * 50)
    print("Training completed!")
    print("=" * 50)
    print(f"Best discovered comparator count: {env.best_found}")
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
