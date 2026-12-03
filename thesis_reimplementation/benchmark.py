"""Measure matched simulator transitions and DQN updates on a fixed replay workload."""

import argparse
from dataclasses import replace
import hashlib
import importlib.util
import json
from pathlib import Path
import random
import statistics
import sys
import time

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

from simulator import Simulator
from train import Config, QNetwork, atomic_json, build, make_optimizer, update, version_info


class HistoricalEncoder(QNetwork):
    """Adapt the archived MLP forward to the same training update and input batches."""

    def __init__(self, config, path, initial):
        super().__init__(config)
        spec = importlib.util.spec_from_file_location('historical_deepq_n', path)
        archived = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(archived)
        self.original = archived.MLPQNetwork(config.width, len(Simulator(config.width).actions),
                                             config.embedding, hidden_dims=[config.hidden] * 2)
        self.original.embedding.load_state_dict(initial.embed.state_dict())
        self.original.mlp.load_state_dict(initial.head[:4].state_dict())
        self.original.linear_proj.load_state_dict(initial.head[4].state_dict())
        self.embed = self.original.embedding
        del self.head

    def forward(self, states):
        device = self.embed.weight.device
        tokens = pad_sequence(states, batch_first=True, padding_value=self.pad).to(device)
        lengths = torch.tensor([s.numel() for s in states], device=device)
        return self.original(tokens, lengths)


def corpus(config, seed):
    cpu = Simulator(config.width)
    rng = random.Random(seed)
    draws, replay = [], []
    for _ in range(max(12, 3072 // config.step_limit)):
        state = cpu.initial
        for offset in range(config.step_limit):
            action = rng.randrange(len(cpu.actions))
            moved = cpu.step(state, action)
            sorted_all = cpu.done(moved)
            terminal = sorted_all or offset + 1 == config.step_limit
            reward = -config.step_penalty + config.terminal_bonus * sorted_all
            draws.append((offset == 0, action, terminal))
            replay.append((state, action, reward, moved, terminal))
            state = moved
            if terminal:
                break
    return draws, replay


def measure(fn, device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        baseline = torch.cuda.memory_allocated(device)
    start = time.perf_counter()
    count = fn()
    if device.type == 'cuda':
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - start
    row = {'count': count, 'seconds': seconds, 'per_second': count / seconds}
    if device.type == 'cuda':
        row.update(resident_cuda_bytes=baseline,
                   peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device),
                   peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(device))
    return row


def run(args):
    torch.set_num_threads(args.threads)
    device = torch.device(args.device)
    config = replace(Config.thesis(args.width, args.seed), fused_adam=args.fused_adam,
                     matrix_pool=args.matrix_pool)
    draws, host_replay = corpus(config, args.seed)
    rng = random.Random(args.seed ^ 0xABCDED)
    batches = [rng.sample(range(len(host_replay)), config.batch)
               for _ in range(args.updates + args.warmup)]
    sims, learning = [], []
    previous = args.backend == 'historical'
    backend = 'reference' if previous else args.backend
    sizes = [t[0].numel() for t in host_replay]
    lengths = np.percentile(sizes, (50, 90, 99)).tolist()
    # Conversion is outside the timer. The subsequent update still includes batch collation.
    cache = {}
    state_device = device if backend == 'reference' else torch.device('cpu')
    state_type = torch.int64 if backend == 'reference' else torch.int32
    def convert(state):
        key = id(state)
        if key not in cache:
            cache[key] = state.to(device=state_device, dtype=state_type)
        return cache[key]
    replay = [(convert(s), a, r, convert(ns), d) for s, a, r, ns, d in host_replay]
    for repeat in range(args.repeats):
        torch.manual_seed(config.seed)
        simulator, online = build(config, device, backend)
        target = type(online)(config).to(device)
        if previous:
            online = HistoricalEncoder(config, args.historical_module, online).to(device)
            target = HistoricalEncoder(config, args.historical_module, target).to(device)
        target.load_state_dict(online.state_dict())
        target.requires_grad_(False)
        optimizer = make_optimizer(online, config)
        def simulate():
            state = simulator.initial
            for reset, action, _ in draws:
                if reset:
                    state = simulator.initial
                state = simulator.step(state, action)
                simulator.done(state)
            return len(draws)
        def learn(selected_batches, start_step):
            for i, idxs in enumerate(selected_batches, start=start_step):
                update(online, target, optimizer, [replay[j] for j in idxs], config.gamma)
                if i % config.target_interval == 0:
                    target.load_state_dict(online.state_dict())
            return len(selected_batches)
        simulate()
        sims.append(measure(simulate, device))
        learn(batches[:args.warmup], 1)
        learning.append(measure(lambda: learn(batches[args.warmup:], args.warmup + 1), device))
        if args.profile and repeat == 0:
            activities = [torch.profiler.ProfilerActivity.CPU]
            if device.type == 'cuda':
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.profiler.profile(activities=activities, record_shapes=True) as trace:
                learn(batches[args.warmup:args.warmup + 8], args.warmup + args.updates + 1)
            events = trace.key_averages()
            sort_by = 'self_device_time_total' if device.type == 'cuda' else 'self_cpu_time_total'
            args.profile.write_text(events.table(sort_by=sort_by, row_limit=24) + '\n')
    report = {'width': args.width, 'backend': args.backend, 'seed': args.seed,
              'fused_adam': args.fused_adam, 'matrix_pool': args.matrix_pool,
              'versions': version_info(device), 'command': sys.argv, 'batch_size': config.batch,
              'embedding': config.embedding, 'replay_transitions': len(host_replay),
              'state_token_count_percentiles_50_90_99': lengths, 'state_token_count_max': max(sizes),
              'warmup_updates': args.warmup, 'simulator': sims, 'update': learning,
              'median_transitions_per_second': statistics.median(row['per_second'] for row in sims),
              'median_updates_per_second': statistics.median(row['per_second'] for row in learning)}
    if previous:
        report['historical_encoder_sha256'] = hashlib.sha256(args.historical_module.read_bytes()).hexdigest()
    atomic_json(args.output, report)
    print(json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--width', type=int, choices=range(4, 15), required=True)
    parser.add_argument('--backend', choices=('reference', 'optimized', 'historical'), required=True)
    parser.add_argument('--historical-module', type=Path)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--seed', type=int, default=7789)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=15)
    parser.add_argument('--updates', type=int, default=150)
    parser.add_argument('--fused-adam', action='store_true')
    parser.add_argument('--matrix-pool', action='store_true')
    parser.add_argument('--repeats', type=int, default=3)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--profile', type=Path, help='PyTorch profile of eight extra untimed updates')
    args = parser.parse_args()
    if args.backend == 'historical' and args.historical_module is None:
        parser.error('historical comparison requires the archived deepq_n.py')
    if args.matrix_pool and args.backend != 'optimized':
        parser.error('matrix pooling requires the optimized backend')
    if min(args.repeats, args.updates, args.threads) < 1 or args.warmup < 0:
        parser.error('repeats, updates, and threads must be positive, and warm-up nonnegative')
    run(args)


if __name__ == '__main__':
    main()
