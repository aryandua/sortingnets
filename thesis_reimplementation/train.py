"""Train a sorting-network policy with the thesis DQN update."""

import argparse
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import random
import signal
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pad_sequence

from simulator import Simulator
from verify import verify


TARGET_SIZES = {4: 5, 5: 9, 6: 12, 7: 16, 8: 19, 9: 25, 10: 29,
                11: 35, 12: 39, 13: 45, 14: 51}


@dataclass(frozen=True)
class Config:
    width: int
    seed: int
    episode_limit: int
    step_limit: int
    replay_size: int
    decay_steps: int
    warmup: int = 10_000
    batch: int = 32
    target_interval: int = 100
    embedding: int = 512
    hidden: int = 512
    lr: float = 3e-5
    gamma: float = 0.99
    epsilon_floor: float = 0.01
    step_penalty: float = 1.0
    terminal_bonus: float = 2.0
    fused_adam: bool = False
    matrix_pool: bool = False

    @classmethod
    def thesis(cls, width, seed):
        return cls(width, seed, 150_000 if width == 14 else 0,
                   512 if width == 14 else 256 if width == 13 else 128,
                   100_000 if width >= 12 else 10_000,
                   7_500_000 if width == 14 else 5_000_000 if width == 13 else 2_500_000)

    def epsilon(self, steps):
        return 1 - (1 - self.epsilon_floor) * min(steps / self.decay_steps, 1)


class QNetwork(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.pad = 1 << config.width
        self.embed = nn.Embedding(self.pad + 1, config.embedding, padding_idx=self.pad)
        self.head = nn.Sequential(nn.Linear(config.embedding, config.hidden), nn.ReLU(),
                                  nn.Linear(config.hidden, config.hidden), nn.ReLU(),
                                  nn.Linear(config.hidden, config.width * (config.width - 1) // 2))

    def forward(self, states):
        device = self.embed.weight.device
        tokens = pad_sequence(states, batch_first=True, padding_value=self.pad).to(device)
        lengths = torch.tensor([s.numel() for s in states], device=device).unsqueeze(1)
        # The padding row stays zero, so summing right-padded rows implements the mask.
        pooled = self.embed(tokens).sum(dim=1) / lengths
        return self.head(pooled)


class Replay:
    def __init__(self, capacity):
        self.capacity = capacity
        self.items = []
        self.position = 0

    def insert(self, experience):
        if len(self.items) < self.capacity:
            self.items.append(experience)
        else:
            self.items[self.position] = experience
        self.position = (self.position + 1) % self.capacity


def targets(reward, terminal, next_q, gamma):
    return reward + gamma * (~terminal) * next_q.amax(dim=1)


def update(online, target, optimizer, experiences, gamma):
    states, actions, rewards, next_states, terminals = zip(*experiences)
    device = online.embed.weight.device
    action = torch.tensor(actions, device=device).unsqueeze(1)
    reward = torch.tensor(rewards, device=device, dtype=torch.float32)
    terminal = torch.tensor(terminals, device=device)
    with torch.no_grad():
        expected = targets(reward, terminal, target(next_states), gamma)
    selected = online(states).gather(1, action).squeeze(1)
    loss = F.mse_loss(selected, expected)
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    optimizer.step()
    return loss.detach(), selected.detach().mean()


def make_optimizer(model, config):
    return torch.optim.Adam(model.parameters(), lr=config.lr,
                            fused=True if config.fused_adam else None)


def version_info(device):
    data = {'python': platform.python_version(), 'platform': platform.platform(),
            'torch': str(torch.__version__), 'torch_cuda': torch.version.cuda,
            'torch_num_threads': torch.get_num_threads(), 'device': str(device)}
    if device.type == 'cuda':
        data['gpu'] = torch.cuda.get_device_name(device)
    return data


def atomic_json(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(data, indent=2) + '\n')
    temp.replace(path)


def atomic_checkpoint(path, data):
    temp = path.with_suffix(path.suffix + '.tmp')
    torch.save(data, temp)
    temp.replace(path)


def log(path, row):
    with path.open('a') as file:
        file.write(json.dumps(row, separators=(',', ':')) + '\n')


def build(config, device, backend):
    if backend == 'reference':
        return Simulator(config.width, device), QNetwork(config).to(device)
    from optimized import FastSimulator, FastQNetwork, MatrixQNetwork
    model = MatrixQNetwork if config.matrix_pool else FastQNetwork
    return FastSimulator(config.width), model(config).to(device)


def train(config, args):
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output / 'latest.pt'
    manifest_path = output / 'manifest.json'
    if (manifest_path.exists() or checkpoint_path.exists()) and not args.resume:
        raise ValueError(f'{output} already contains a run; resume or use a new directory')
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(config.seed)
    rng = random.Random(config.seed)
    sample_rng = random.Random(config.seed ^ 0xABCDED)
    simulator, online = build(config, device, args.backend)
    target = type(online)(config).to(device)
    target.load_state_dict(online.state_dict())
    target.requires_grad_(False)
    optimizer = make_optimizer(online, config)
    replay = Replay(config.replay_size)
    episode = steps = updates = 0
    best = first_target = None
    elapsed = 0.0
    started = time.time()
    trajectory = []
    episode_return = 0.0
    state = simulator.initial
    if args.resume:
        saved = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
        saved_config = Config(**saved['config'])
        if args.switch_pooling:
            saved_config = replace(saved_config, matrix_pool=config.matrix_pool)
        if saved_config != config or saved['backend'] != args.backend:
            raise ValueError('checkpoint config/backend must match')
        online.load_state_dict(saved['online'])
        target.load_state_dict(saved['target'])
        optimizer.load_state_dict(saved['optimizer'])
        episode, steps, updates = saved['episode'], saved['steps'], saved['updates']
        best, first_target, elapsed = saved['best'], saved['first_target'], saved['elapsed']
        started = saved.get('started_unix', started - elapsed)
        trajectory, episode_return = saved['trajectory'], saved['episode_return']
        replay.items, replay.position = saved['replay'], saved['position']
        if args.backend == 'reference' and device.type != 'cpu':
            moved = {}
            def move(tensor):
                key = id(tensor)
                if key not in moved:
                    moved[key] = tensor.to(device)
                return moved[key]
            replay.items = [(move(s), a, r, move(ns), d) for s, a, r, ns, d in replay.items]
        state = saved['state'].to(simulator.initial.device)
        rng.setstate(saved['rng'])
        sample_rng.setstate(saved['sample_rng'])
        torch.set_rng_state(saved['torch_rng'])
        if device.type == 'cuda' and saved['cuda_rng'] is not None:
            torch.cuda.set_rng_state_all(saved['cuda_rng'])
    else:
        atomic_json(manifest_path, {'config': asdict(config), 'backend': args.backend,
                                   'started_utc': datetime.fromtimestamp(started, timezone.utc).isoformat(),
                                   'versions': version_info(device), 'command': sys.argv})

    interrupted = False
    def interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)

    def synchronize():
        if device.type == 'cuda':
            torch.cuda.synchronize(device)

    def checkpoint():
        synchronize()
        payload = dict(config=asdict(config), backend=args.backend, online=online.state_dict(),
                       target=target.state_dict(), optimizer=optimizer.state_dict(), episode=episode,
                       steps=steps, updates=updates, best=best, first_target=first_target,
                       elapsed=elapsed + time.perf_counter() - start, started_unix=started,
                       rng=rng.getstate(),
                       sample_rng=sample_rng.getstate(), torch_rng=torch.get_rng_state(),
                       cuda_rng=torch.cuda.get_rng_state_all() if device.type == 'cuda' else None,
                       trajectory=trajectory, state=state, episode_return=episode_return,
                       replay=replay.items, position=replay.position)
        if episode in args.policy_at and not trajectory:
            snapshot = {k: payload[k] for k in ('online', 'config', 'episode', 'backend', 'steps')}
            atomic_checkpoint(output / f'policy-{episode}.pt', snapshot)
        atomic_checkpoint(checkpoint_path, payload)

    initial_steps, initial_updates, initial_episode = steps, updates, episode
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    synchronize()
    start = time.perf_counter()
    latest_loss = latest_q = None
    stopped = 'episode_limit'
    while not config.episode_limit or episode < config.episode_limit:
        if first_target and config.width < 14 and not args.keep_after_target:
            stopped = 'verified_target'
            break
        if interrupted or (args.seconds and time.perf_counter() - start >= args.seconds):
            stopped = 'signal' if interrupted else 'time_budget'
            break
        if args.max_steps and steps >= args.max_steps:
            stopped = 'step_budget'
            break
        explore = steps < config.warmup or rng.random() < config.epsilon(steps)
        if explore:
            action = rng.randrange(len(simulator.actions))
        else:
            with torch.no_grad():
                action = online((state,)).argmax(dim=1).item()
        next_state = simulator.step(state, action)
        trajectory.append(simulator.actions[action])
        sorted_all = simulator.done(next_state)
        terminal = sorted_all or len(trajectory) == config.step_limit
        reward = -config.step_penalty + (config.terminal_bonus if sorted_all else 0.0)
        episode_return += reward
        replay.insert((state, action, reward, next_state, terminal))
        steps += 1
        if steps > config.warmup and len(replay.items) >= config.batch:
            latest_loss, latest_q = update(online, target, optimizer,
                                          sample_rng.sample(replay.items, config.batch), config.gamma)
            updates += 1
            if updates % config.target_interval == 0:
                target.load_state_dict(online.state_dict())
        state = next_state
        if not terminal:
            continue
        episode += 1
        if sorted_all and (best is None or len(trajectory) < best['comparator_count']):
            proof = verify(config.width, trajectory)
            if not proof['valid']:
                raise RuntimeError(f'simulator yielded a false success: {proof}')
            synchronize()
            verified = time.time()
            best = {'width': config.width, 'seed': config.seed, 'episode': episode, 'steps': steps,
                    'elapsed_seconds': elapsed + time.perf_counter() - start,
                    'verified_utc': datetime.fromtimestamp(verified, timezone.utc).isoformat(),
                    'wall_seconds_to_verified': verified - started,
                    'comparators': trajectory.copy(), **proof}
            log(output / 'improvements.jsonl', best)
            atomic_json(output / 'best.json', best)
            if not first_target and len(trajectory) <= TARGET_SIZES[config.width]:
                first_target = best
                atomic_json(output / 'first-target.json', best)
        if episode == 1 or episode % args.log_every == 0:
            log(output / 'training.jsonl', {'episode': episode, 'steps': steps, 'updates': updates,
                                            'return': episode_return, 'episode_steps': len(trajectory),
                                            'epsilon': config.epsilon(steps), 'sorted': sorted_all,
                                            'loss': latest_loss.item() if latest_loss is not None else None,
                                            'mean_selected_q': latest_q.item() if latest_q is not None else None})
        trajectory = []
        episode_return = 0.0
        state = simulator.initial
        if episode % args.checkpoint_every == 0 or episode in args.policy_at:
            checkpoint()

    synchronize()
    duration = time.perf_counter() - start
    summary = {'width': config.width, 'seed': config.seed, 'backend': args.backend, 'stop': stopped,
               'matrix_pool': config.matrix_pool, 'fused_adam': config.fused_adam,
               'steps': steps, 'updates': updates, 'episodes': episode,
               'session_seconds': duration, 'elapsed_seconds': elapsed + duration,
               'env_steps_per_second': (steps - initial_steps) / duration,
               'updates_per_second': (updates - initial_updates) / duration,
               'episodes_per_second': (episode - initial_episode) / duration,
               'wall_seconds_since_start': time.time() - started, 'best': best,
               'first_target': first_target}
    if device.type == 'cuda':
        summary['peak_cuda_allocated_bytes'] = torch.cuda.max_memory_allocated(device)
        summary['peak_cuda_reserved_bytes'] = torch.cuda.max_memory_reserved(device)
    checkpoint()
    log(output / 'sessions.jsonl', {**summary, 'versions': version_info(device), 'command': sys.argv})
    atomic_json(output / 'summary.json', summary)
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width', required=True, choices=range(4, 15), type=int)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--backend', choices=('reference', 'optimized'), default='reference')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', default=1, type=int)
    parser.add_argument('--max-steps', default=0, type=int)
    parser.add_argument('--seconds', default=0, type=float)
    parser.add_argument('--checkpoint-every', default=5_000, type=int)
    parser.add_argument('--log-every', default=100, type=int)
    parser.add_argument('--policy-at', nargs='*', default=[70_000, 100_000, 125_000, 150_000], type=int)
    parser.add_argument('--step-penalty', type=float)
    parser.add_argument('--terminal-bonus', type=float)
    parser.add_argument('--fused-adam', action='store_true')
    parser.add_argument('--matrix-pool', action='store_true')
    parser.add_argument('--switch-pooling', action='store_true',
                        help='resume an optimized run with the other equivalent mean-pooling implementation')
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--keep-after-target', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='reduced schedule for end-to-end tests')
    args = parser.parse_args()
    if min(args.threads, args.checkpoint_every, args.log_every) < 1:
        parser.error('threads, checkpoint interval, and log interval must be positive')
    if args.matrix_pool and args.backend != 'optimized':
        parser.error('matrix pooling requires the optimized backend')
    if args.switch_pooling and (not args.resume or args.backend != 'optimized'):
        parser.error('switching pooling requires resuming an optimized run')
    config = replace(Config.thesis(args.width, args.seed), fused_adam=args.fused_adam,
                     matrix_pool=args.matrix_pool)
    for field in ('step_penalty', 'terminal_bonus'):
        if getattr(args, field) is not None:
            config = replace(config, **{field: getattr(args, field)})
    if args.smoke:
        config = replace(config, warmup=32, replay_size=256, embedding=32, hidden=32,
                         decay_steps=2048, episode_limit=500)
    train(config, args)


if __name__ == '__main__':
    main()
