"""Reproduce the fixed-prefix, published-prefix, and zero-shot evaluations."""

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import product
import json
from pathlib import Path
import random
import sys

import torch

from simulator import comparators
from train import Config, TARGET_SIZES, atomic_json, version_info
from verify import layers, verify


EPSILONS = (0.05, 0.10, 0.15, 0.20, 0.25)


def canonical_layers(width, path):
    return tuple(tuple(sorted(layer)) for layer in layers(width, path))


class Rollouts:
    def __init__(self, config, model, device, backend, seed):
        self.config = config
        self.model = model.eval()
        self.device = device
        self.backend = backend
        self.rng = random.Random(seed)

    def at_width(self, width):
        from simulator import Simulator
        if self.backend == 'reference':
            self.simulator = Simulator(width, self.device)
        else:
            from optimized import FastSimulator
            self.simulator = FastSimulator(width)
        self.width = width
        valid = set(self.simulator.actions)
        self.valid_ids = torch.tensor([i for i, pair in enumerate(comparators(self.config.width))
                                       if pair in valid], device=self.device)

    @torch.inference_mode()
    def batch(self, prefixes, epsilon, max_suffix):
        simulator = self.simulator
        paths = [[tuple(pair) for pair in prefix] for prefix in prefixes]
        states = [simulator.prefix(prefix) for prefix in paths]
        solved = [simulator.done(state) for state in states]
        active = [i for i in range(len(paths)) if not solved[i]]
        for step in range(max_suffix):
            if not active:
                break
            greedy = []
            actions = {}
            for i in active:
                if epsilon and self.rng.random() < epsilon:
                    actions[i] = self.rng.randrange(len(simulator.actions))
                else:
                    greedy.append(i)
            if greedy:
                q_values = self.model([states[i] for i in greedy]).index_select(1, self.valid_ids)
                actions.update(zip(greedy, q_values.argmax(dim=1).tolist()))
            remaining = []
            for i in active:
                state = states[i]
                moved = simulator.step(state, actions[i])
                states[i] = moved
                comparator = simulator.actions[actions[i]]
                paths[i].append(comparator)
                solved[i] = simulator.done(moved)
                if solved[i]:
                    continue
                if epsilon == 0 and (state is moved or torch.equal(state, moved)):
                    # The frozen greedy policy repeats the same action at a fixed point.
                    paths[i].extend([comparator] * (max_suffix - step - 1))
                else:
                    remaining.append(i)
            active = remaining
        rows = []
        for prefix, path, completed in zip(prefixes, paths, solved):
            proof = verify(self.width, path)
            if proof['valid'] != completed:
                raise RuntimeError(f'simulator and independent verifier disagree: {proof}')
            rows.append({'width': self.width, 'prefix': prefix, 'epsilon': epsilon,
                         'suffix_count': len(path) - len(prefix), 'comparators': path, **proof})
        return rows


def fixed_prefix(runner, batch_size, smoke):
    prefixes = list(product(runner.simulator.actions, repeat=2))
    if smoke:
        prefixes = prefixes[:8]
    # Disjoint comparators commute. Reuse their greedy suffix, then verify each ordered list.
    canonical = [tuple(sorted((a, b))) if set(a).isdisjoint(b) else (a, b)
                 for a, b in prefixes]
    unique = list(dict.fromkeys(canonical))
    representatives = {}
    for start in range(0, len(unique), batch_size):
        batch = unique[start:start + batch_size]
        representatives.update(zip(batch, runner.batch(batch, 0.0, 100)))
    rows = []
    for prefix, key in zip(prefixes, canonical):
        row = representatives[key]
        if prefix != key:
            path = [*prefix, *row['comparators'][2:]]
            proof = verify(runner.width, path)
            if proof['valid'] != row['valid']:
                raise RuntimeError(f'commuting prefix changed sortedness: {prefix}')
            row = {**row, 'prefix': prefix, 'comparators': path, **proof}
        rows.append(row)
    return rows, len(unique)


def run(args):
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    config = Config(**checkpoint['config'])
    if config.width != 14 and not args.smoke:
        raise ValueError('Section 4.5 requires a width-14 checkpoint')
    if args.experiment == 'published' and not args.published:
        raise ValueError('published completion requires --published with the layered source network')
    backend = args.backend or checkpoint['backend']
    pooling = args.pooling
    # Evaluation can use either implementation with the same checkpoint parameters.
    if backend == 'reference':
        if pooling != 'checkpoint':
            raise ValueError('selecting a pooling implementation requires the optimized backend')
        from train import QNetwork
        model = QNetwork(config).to(device)
        pooling = 'padded'
    else:
        from optimized import FastQNetwork, MatrixQNetwork
        if pooling == 'checkpoint':
            pooling = 'matrix' if config.matrix_pool else 'embedding-bag'
        model = (MatrixQNetwork if pooling == 'matrix' else FastQNetwork)(config).to(device)
    model.load_state_dict(checkpoint['online'])
    runner = Rollouts(config, model, device, backend, args.seed)
    rows = []
    extras = {}
    if args.experiment == 'fixed-prefix':
        runner.at_width(config.width)
        rows, extras['distinct_rollouts'] = fixed_prefix(runner, args.batch, args.smoke)
    elif args.experiment == 'published':
        runner.at_width(config.width)
        published = json.loads(args.published.read_text())
        published_layers = published['layers']
        ideal = [p for layer in published_layers for p in layer]
        if config.width != published['width'] or not verify(config.width, ideal)['valid']:
            raise ValueError('published source comparator list fails verification')
        prefix = [p for layer in published_layers[:7] for p in layer]
        rows = runner.batch([prefix], 0.0, 100)
        got = rows[0]['comparators']
        extras['source'] = published['source']
        extras['published_count'] = len(ideal)
        extras['published_prefix_count'] = len(prefix)
        extras['same_up_to_commuting_disjoint_comparators'] = (
            canonical_layers(config.width, got) == canonical_layers(config.width, ideal))
    else:
        for width in range(4, config.width):
            runner.at_width(width)
            for epsilon in EPSILONS:
                for offset in range(0, 20, args.batch):
                    # Use the standard episode cap for the target width.
                    cap = Config.thesis(width, args.seed).step_limit
                    group = runner.batch([()] * min(args.batch, 20 - offset), epsilon, cap)
                    rows.extend({**row, 'episode': offset + i + 1} for i, row in enumerate(group))
                    if args.smoke:
                        break
        groups = []
        for width, epsilon in product(range(4, config.width), EPSILONS):
            trials = [row for row in rows if row['width'] == width and row['epsilon'] == epsilon]
            successes = [row for row in trials if row['valid']]
            best = min(successes, key=lambda row: (row['comparator_count'], row['depth']), default=None)
            groups.append({'width': width, 'epsilon': epsilon, 'trials': len(trials),
                           'solved': len(successes), 'best': best})
        extras['zero_shot_by_width_and_epsilon'] = groups
    valid = [row for row in rows if row['valid']]
    at_target = [row for row in valid if row['comparator_count'] == TARGET_SIZES[row['width']]]
    summary = dict(experiment=args.experiment, seed=args.seed, policy_config=asdict(config),
                   policy_episode=checkpoint['episode'], policy_steps=checkpoint['steps'],
                   checkpoint=str(args.checkpoint), backend=backend, pooling=pooling,
                   versions=version_info(device),
                   command=sys.argv, challenges=len(rows), solved=len(valid),
                   successes_by_comparator_count=dict(sorted(Counter(
                       row['comparator_count'] for row in valid).items())),
                   unique_ordered_lists_at_target=len({tuple(row['comparators']) for row in at_target}),
                   unique_layer_schedules_at_target=len({(row['width'], canonical_layers(
                       row['width'], row['comparators'])) for row in at_target}),
                   best_by_width={n: min((row for row in valid if row['width'] == n),
                                         key=lambda row: row['comparator_count'], default=None)
                                  for n in sorted({row['width'] for row in rows})}, **extras)
    args.output.mkdir(parents=True, exist_ok=True)
    atomic_json(args.output / 'summary.json', summary)
    with (args.output / 'episodes.jsonl').open('w') as file:
        for row in rows:
            file.write(json.dumps(row, separators=(',', ':')) + '\n')
    print(json.dumps(summary), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('experiment', choices=('fixed-prefix', 'published', 'zero-shot'))
    parser.add_argument('--checkpoint', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--published', type=Path)
    parser.add_argument('--seed', required=True, type=int)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', default=1, type=int)
    parser.add_argument('--backend', choices=('reference', 'optimized'))
    parser.add_argument('--pooling', choices=('checkpoint', 'embedding-bag', 'matrix'), default='checkpoint')
    parser.add_argument('--batch', type=int, default=20)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    if args.batch < 1:
        parser.error('--batch must be positive')
    run(args)


if __name__ == '__main__':
    main()
