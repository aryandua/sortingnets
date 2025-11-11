import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import time
from collections import defaultdict
import cProfile
import pstats
from deepq_n import QNetwork, ReplayBuffer
from sorting_network_env import SortingNetwork

def train_dqn(
    env,
    qnet,
    target_qnet,
    num_episodes=1000,
    max_steps_per_episode=200,
    batch_size=64,
    gamma=0.99,
    lr=1e-4,
    buffer_capacity=100000,
    start_epsilon=1.0,
    end_epsilon=0.01,
    epsilon_decay_steps=50000,
    target_update_freq=1000,
    learning_frequency=4,
    use_mixed_precision=True,
    device="cuda",
    save_freq=1000,
    checkpoint_path="checkpoints"
):
    # Timing dictionary
    timings = defaultdict(float)
    
    # Create checkpoint directory
    import os
    os.makedirs(checkpoint_path, exist_ok=True)
    
    # Move networks to GPU at start
    qnet = qnet.to(device)
    target_qnet = target_qnet.to(device)
    
    # Enable training mode
    qnet.train()
    target_qnet.eval()
    
    # Check if environment returns GPU tensors for better performance
    use_gpu_tensors = getattr(env, 'return_gpu_tensors', False)
    
    # Pre-allocate tensors (only needed if env returns numpy arrays)
    if not use_gpu_tensors:
        s_tensor = torch.empty((1, env.observation_space.shape[0]), dtype=torch.float32, device=device)

    optimizer = optim.Adam(qnet.parameters(), lr=lr)
    replay_buffer = ReplayBuffer(buffer_capacity, device=device)
    
    # Add learning rate scheduler
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode='max', factor=0.5, patience=1000, min_lr=1e-6
    )

    epsilon = start_epsilon
    epsilon_decay = (start_epsilon - end_epsilon) / epsilon_decay_steps

    global_step = 0
    all_rewards = []
    all_losses = []
    all_q_values = []

    # Create gradient scaler for mixed precision training (if enabled)
    scaler = torch.cuda.amp.GradScaler() if use_mixed_precision else None
    
    # Performance optimizations enabled:
    if use_gpu_tensors:
        print("✓ GPU tensor mode enabled - avoiding CPU↔GPU transfers")
    print(f"✓ Mixed precision training: {use_mixed_precision}")
    print(f"✓ Learning frequency: every {learning_frequency} steps")
    print()

    for episode in range(num_episodes):
        episode_start = time.time()
        obs, _ = env.reset()
        done = False
        ep_reward = 0.0
        steps = 0

        while not done and steps < max_steps_per_episode:
            step_start = time.time()
            steps += 1
            global_step += 1

            # Epsilon-greedy action selection
            action_start = time.time()
            if np.random.rand() < epsilon:
                action = env.action_space.sample()
            else:
                with torch.no_grad():
                    if use_gpu_tensors:
                        # Fast path: obs is already a GPU tensor
                        q_values = qnet(obs.unsqueeze(0))
                    else:
                        # Slow path: obs is numpy, need to convert
                        s_tensor[0] = torch.from_numpy(obs)
                        q_values = qnet(s_tensor)
                    action = q_values.argmax(dim=1).item()
                    # Track Q-values for monitoring (only occasionally to avoid sync overhead)
                    if steps % 10 == 0:  # Sample every 10 steps instead of every step
                        all_q_values.append(q_values.max().item())
            timings['action_selection'] += time.time() - action_start

            # Decay epsilon
            if epsilon > end_epsilon:
                epsilon -= epsilon_decay

            # Step environment
            env_start = time.time()
            next_obs, reward, done, truncated, info = env.step(action)
            timings['env_step'] += time.time() - env_start

            # Store in replay
            replay_start = time.time()
            if use_gpu_tensors:
                # Fast path: convert GPU tensor to numpy only once for storage
                # This is unavoidable since replay buffer stores CPU data
                obs_np = obs.cpu().numpy()
                next_obs_np = next_obs.cpu().numpy()
                replay_buffer.push(obs_np, action, reward, next_obs_np, float(done))
            else:
                # Slow path: obs is already numpy
                replay_buffer.push(obs, action, reward, next_obs, float(done))
            timings['replay_push'] += time.time() - replay_start

            obs = next_obs
            ep_reward += reward

            # Learn from replay buffer if we have enough samples
            if len(replay_buffer) > batch_size and global_step % learning_frequency == 0:
                learn_start = time.time()
                batch = replay_buffer.sample(batch_size)
                loss = _update_q_net(qnet, target_qnet, batch, optimizer, gamma, device, scaler, use_mixed_precision)
                # Only track loss occasionally to avoid sync overhead
                if len(all_losses) < 1000 or global_step % 100 == 0:
                    all_losses.append(loss)
                timings['learning'] += time.time() - learn_start

            # Update target network (skip first step since we already initialized it)
            if global_step > 0 and global_step % target_update_freq == 0:
                target_start = time.time()
                target_qnet.load_state_dict(qnet.state_dict())
                timings['target_update'] += time.time() - target_start

            timings['step_total'] += time.time() - step_start

        timings['episode_total'] += time.time() - episode_start
        all_rewards.append(ep_reward)
        
        # Update learning rate scheduler based on recent performance
        if len(all_rewards) >= 100:
            avg_reward_100 = np.mean(all_rewards[-100:])
            scheduler.step(avg_reward_100)

        if (episode+1) % 10 == 0:
            avg_reward_10 = np.mean(all_rewards[-10:])
            avg_loss = np.mean(all_losses[-100:]) if all_losses else 0.0
            avg_q = np.mean(all_q_values[-100:]) if all_q_values else 0.0
            
            print(f"Episode {episode+1}/{num_episodes}:")
            print(f"  Avg reward (last 10): {avg_reward_10:.3f}")
            print(f"  Avg loss (last 100): {avg_loss:.4f}")
            print(f"  Avg Q-value (last 100): {avg_q:.3f}")
            print(f"  Epsilon: {epsilon:.3f}")
            print(f"  Best found: {env.best_found} comparators")
            print(f"  LR: {optimizer.param_groups[0]['lr']:.6f}")
            
            # Print timing statistics every 100 episodes
            if (episode+1) % 100 == 0:
                print("\nTiming Statistics (seconds):")
                total_time = timings['episode_total']
                for key, value in sorted(timings.items()):
                    print(f"  {key}: {value:.3f} ({100 * value / total_time:.1f}%)")
            print()
        
        # Save checkpoint periodically
        if (episode+1) % save_freq == 0:
            checkpoint = {
                'episode': episode + 1,
                'qnet_state_dict': qnet.state_dict(),
                'target_qnet_state_dict': target_qnet.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'epsilon': epsilon,
                'global_step': global_step,
                'all_rewards': all_rewards,
                'best_found': env.best_found,
                'best_actions': env.best_actions,
            }
            checkpoint_file = os.path.join(checkpoint_path, f"checkpoint_ep{episode+1}.pt")
            torch.save(checkpoint, checkpoint_file)
            print(f"Saved checkpoint to {checkpoint_file}")
        
        # Early stopping if we found optimal or better solution
        if env.best_known is not None and env.best_found <= env.best_known:
            print(f"\n🎉 Found optimal or better solution! {env.best_found} <= {env.best_known}")
            print(f"Stopping early at episode {episode+1}")
            break

    return all_rewards, all_losses, all_q_values


def _update_q_net(qnet, target_qnet, batch, optimizer, gamma, device, scaler=None, use_mixed_precision=False):
    """
    One gradient update step for the DQN, optimized for speed.
    Properly handles mixed precision training with gradient scaling.
    """
    states, actions, rewards, next_states, dones = batch
    
    # Compute current Q values and target Q values
    if use_mixed_precision and scaler is not None:
        # Mixed precision path
        with torch.cuda.amp.autocast():
            # Current Q-values - only compute for taken actions
            current_q = qnet(states).gather(1, actions.unsqueeze(1)).squeeze(1)
            
            # Target Q-values (still needs no_grad, even in autocast)
            with torch.no_grad():
                next_q_max = target_qnet(next_states).max(dim=1)[0]
                target = rewards + gamma * next_q_max * (1 - dones)

            loss = nn.functional.smooth_l1_loss(current_q, target)

        # Optimize with gradient scaling
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        # Unscale before clipping
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(qnet.parameters(), max_norm=10.0)
        scaler.step(optimizer)
        scaler.update()
    else:
        # Standard precision path
        # Current Q-values
        current_q = qnet(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Target Q-values
        with torch.no_grad():
            next_q_max = target_qnet(next_states).max(dim=1)[0]
            target = rewards + gamma * next_q_max * (1 - dones)

        loss = nn.functional.smooth_l1_loss(current_q, target)

        # Optimize
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(qnet.parameters(), max_norm=10.0)
        optimizer.step()
    
    return loss.item()



if __name__ == "__main__":
    # Enable detailed Python profiling
    profiler = cProfile.Profile()
    profiler.enable()
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    n = 10
    best_known = 29  # from prior research

    # Enable GPU tensor returns for better performance (avoids CPU↔GPU transfers)
    env = SortingNetwork(num_inputs=n, best_known=best_known, device=device, return_gpu_tensors=True)

    input_dim = env.observation_space.shape[0]
    output_dim = env.action_space.n

    qnet = QNetwork(input_dim, output_dim, layer_size=1024, num_layers=4).to(device)
    target_qnet = QNetwork(input_dim, output_dim, layer_size=1024, num_layers=4).to(device)
    target_qnet.load_state_dict(qnet.state_dict())

    # Limit max steps to 2x best known to encourage efficiency
    max_steps = min(best_known * 2, 100) if best_known else 100
    
    rewards_history, losses_history, q_values_history = train_dqn(
        env, qnet, target_qnet,
        num_episodes=20000,          # Increased episodes for better exploration
        max_steps_per_episode=max_steps,  # Limited to 2x best known
        batch_size=256,              # Larger batch size for more stable gradients
        gamma=0.99,                  # Standard discount factor
        lr=3e-4,                     # Slightly higher learning rate
        buffer_capacity=500000,      # Larger replay buffer
        start_epsilon=1.0,
        end_epsilon=0.01,            # Lower final exploration rate
        epsilon_decay_steps=200000,  # Slower epsilon decay for better exploration
        target_update_freq=2000,     # Less frequent target updates for stability
        learning_frequency=4,        # Learn every 4 steps
        use_mixed_precision=True,    # Enable mixed precision for speed
        device=device,
        save_freq=1000,              # Save checkpoint every 1000 episodes
        checkpoint_path="checkpoints"
    )

    print("\n" + "="*50)
    print("Training completed!")
    print("="*50)
    print(f"Best discovered comparator count: {env.best_found}")
    print(f"Target (best known): {best_known}")
    if env.best_found <= best_known:
        print("✓ SUCCESS: Found optimal or better solution!")
    else:
        print(f"✗ Gap: {env.best_found - best_known} comparators from optimal")
    print(f"\nBest actions sequence ({len(env.best_actions)} comparators):")
    for i, (a, b) in enumerate(env.best_actions, 1):
        print(f"  {i}. Compare-swap({a}, {b})")
    
    # Save final model
    final_checkpoint = {
        'qnet_state_dict': qnet.state_dict(),
        'target_qnet_state_dict': target_qnet.state_dict(),
        'best_found': env.best_found,
        'best_actions': env.best_actions,
        'rewards_history': rewards_history,
    }
    torch.save(final_checkpoint, "checkpoints/final_model.pt")
    print(f"\nFinal model saved to checkpoints/final_model.pt")
    
    # Print profiling results
    profiler.disable()
    stats = pstats.Stats(profiler).sort_stats('cumulative')
    stats.print_stats(30)  # Print top 30 time-consuming functions
