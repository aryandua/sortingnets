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
    device="cuda"
):
    # Timing dictionary
    timings = defaultdict(float)
    
    # Move networks to GPU at start
    qnet = qnet.to(device)
    target_qnet = target_qnet.to(device)
    
    # Enable training mode
    qnet.train()
    target_qnet.eval()
    
    # Pre-allocate tensors
    s_tensor = torch.empty((1, env.observation_space.shape[0]), dtype=torch.float32, device=device)

    optimizer = optim.Adam(qnet.parameters(), lr=lr)
    replay_buffer = ReplayBuffer(buffer_capacity, device=device)

    epsilon = start_epsilon
    epsilon_decay = (start_epsilon - end_epsilon) / epsilon_decay_steps

    global_step = 0
    all_rewards = []

    # Create gradient scaler for mixed precision training
    scaler = torch.cuda.amp.GradScaler()
    
    # Learning mini-batch accumulation
    learning_frequency = 4  # Only learn every 4 steps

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
                # Reuse pre-allocated tensor
                s_tensor[0] = torch.from_numpy(obs)
                with torch.no_grad():
                    q_values = qnet(s_tensor)
                action = q_values.argmax(dim=1).item()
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
            replay_buffer.push(obs, action, reward, next_obs, float(done))
            timings['replay_push'] += time.time() - replay_start

            obs = next_obs
            ep_reward += reward

            # Learn from replay buffer if we have enough samples
            if len(replay_buffer) > batch_size and global_step % learning_frequency == 0:
                learn_start = time.time()
                batch = replay_buffer.sample(batch_size)
                loss = _update_q_net(qnet, target_qnet, batch, optimizer, gamma, device)
                timings['learning'] += time.time() - learn_start

            # Update target network
            if global_step % target_update_freq == 0:
                target_start = time.time()
                target_qnet.load_state_dict(qnet.state_dict())
                timings['target_update'] += time.time() - target_start

            timings['step_total'] += time.time() - step_start

        timings['episode_total'] += time.time() - episode_start
        all_rewards.append(ep_reward)

        if (episode+1) % 10 == 0:
            avg_reward_10 = np.mean(all_rewards[-10:])
            print(f"Episode {episode+1}, avg reward last 10: {avg_reward_10:.3f}, eps={epsilon:.3f}")
            # Print timing statistics every 10 episodes
            print("\nTiming Statistics (seconds):")
            total_time = timings['episode_total']
            for key, value in timings.items():
                print(f"{key}: {value:.3f} ({100 * value / total_time:.1f}%)")
            print()

    return all_rewards


def _update_q_net(qnet, target_qnet, batch, optimizer, gamma, device):
    """
    One gradient update step for the DQN, optimized for speed.
    """
    states, actions, rewards, next_states, dones = batch
    
    # Compute current Q values and target Q values in a single batch
    with torch.cuda.amp.autocast():  # Enable automatic mixed precision
        # Current Q-values - only compute for taken actions
        current_q = qnet(states).gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # Target Q-values
        with torch.no_grad():
            next_q_max = target_qnet(next_states).max(dim=1)[0]
            target = rewards + gamma * next_q_max * (1 - dones)

        loss = nn.functional.smooth_l1_loss(current_q, target)

    # Optimize
    optimizer.zero_grad(set_to_none=True)  # Slightly faster than set_to_zero
    loss.backward()
    # Add gradient clipping to prevent exploding gradients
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

    env = SortingNetwork(num_inputs=n, best_known=best_known, device=device)

    input_dim = env.observation_space.shape[0]
    output_dim = env.action_space.n

    qnet = QNetwork(input_dim, output_dim, layer_size=1024, num_layers=4).to(device)
    target_qnet = QNetwork(input_dim, output_dim, layer_size=1024, num_layers=4).to(device)
    target_qnet.load_state_dict(qnet.state_dict())

    rewards_history = train_dqn(
        env, qnet, target_qnet,
        num_episodes=20000,          # Increased episodes for better exploration
        max_steps_per_episode=500,   # Increased steps since finding optimal network might take longer
        batch_size=256,              # Larger batch size for more stable gradients
        gamma=0.99,                  # Standard discount factor
        lr=3e-4,                     # Slightly higher learning rate
        buffer_capacity=500000,      # Larger replay buffer
        start_epsilon=1.0,
        end_epsilon=0.01,            # Lower final exploration rate
        epsilon_decay_steps=200000,  # Slower epsilon decay for better exploration
        target_update_freq=2000,     # Less frequent target updates for stability
        device=device
    )

    print("Training done.")
    print("Best discovered comparator count:", env.best_found)
    print("Best actions:\n", env.best_actions)
    
    # Print profiling results
    profiler.disable()
    stats = pstats.Stats(profiler).sort_stats('cumulative')
    stats.print_stats(30)  # Print top 30 time-consuming functions
