"""Compare simulator against scalar enumeration and check the DQN Bellman target."""

from dataclasses import replace
import argparse
from itertools import product
import json
from pathlib import Path
import random

import torch

from simulator import Simulator
from train import Config, QNetwork, targets, update
from verify import layers, verify


def scalar_outputs(width, pairs):
    result = []
    for values in product((0, 1), repeat=width):
        wires = list(values)
        for i, j in pairs:
            if wires[i] > wires[j]:
                wires[i], wires[j] = wires[j], wires[i]
        assert sum(wires) == sum(values)
        result.append(wires)
    return result


def check_reference():
    rng = random.Random(177)
    appendix = json.loads(Path(__file__).with_name('data').joinpath('appendix.json').read_text())
    sequences = {row['width']: row['comparators'] for row in appendix}
    for width in range(4, 15):
        env = Simulator(width)
        candidates = [[], rng.choices(env.actions, k=30)]
        if width in sequences:
            candidates.append(sequences[width])
        for pairs in candidates:
            outputs = scalar_outputs(width, pairs)
            expected = sorted({sum(v << i for i, v in enumerate(row)) for row in outputs})
            failed = sum(values != sorted(values) for values in outputs)
            state = env.prefix(pairs)
            assert state.tolist() == expected
            assert env.done(state) == (failed == 0)
            assert verify(width, pairs)['failed_input_count'] == failed
    assert Simulator(4).prefix([(1, 3)]).tolist() == [0, 1, 4, 5, 8, 9, 10, 11, 12, 13, 14, 15]
    assert len(layers(4, [(0, 1), (2, 3), (1, 2), (0, 3)])) == 2
    expected = torch.tensor([0.5, 3.0])
    reward = torch.tensor([-1.0, 3.0])
    terminal = torch.tensor([False, True])
    q_values = torch.tensor([[6.0, 0.0], [100.0, -100.0]])
    torch.testing.assert_close(targets(reward, terminal, q_values, 0.25), expected)
    config = replace(Config.thesis(4, 41), embedding=8, hidden=8)
    env = Simulator(4)
    online, target = QNetwork(config), QNetwork(config)
    online_before = [value.clone() for value in online.parameters()]
    target_before = [value.clone() for value in target.parameters()]
    optimizer = torch.optim.Adam(online.parameters(), lr=config.lr)
    a, b = env.initial, env.step(env.initial, 0)
    update(online, target, optimizer, [(a, 0, -1, b, False), (b, 3, 0, a, True)], config.gamma)
    assert any(not torch.equal(a, b) for a, b in zip(online_before, online.parameters()))
    assert all(torch.equal(a, b) for a, b in zip(target_before, target.parameters()))
    assert all(p.grad is None for p in target.parameters())
    print('Reference passed: scalar state and verifier, widths 4–14; Bellman target and update.')


def check_optimized(device, fused_adam, matrix_pool, full_size):
    from optimized import FastQNetwork, FastSimulator, MatrixQNetwork

    optimized_model = MatrixQNetwork if matrix_pool else FastQNetwork

    rng = random.Random(177)
    for width in range(4, 15):
        reference, fast = Simulator(width, device), FastSimulator(width)
        for sequence in range(2):
            a, b = reference.initial, fast.initial
            for _ in range(60):
                action = rng.randrange(len(reference.actions))
                a, b = reference.step(a, action), fast.step(b, action)
                torch.testing.assert_close(a.cpu(), b, rtol=0, atol=0, check_dtype=False)
                assert reference.done(a) == fast.done(b)

    for width in (4, 8, 14):
        size = 512 if full_size and width == 14 else 32
        config = replace(Config.thesis(width, 41), embedding=size, hidden=size)
        reference, fast = Simulator(width, device), FastSimulator(width)
        online, online_fast = QNetwork(config).to(device), optimized_model(config).to(device)
        target, target_fast = QNetwork(config).to(device), optimized_model(config).to(device)
        online_fast.load_state_dict(online.state_dict())
        target_fast.load_state_dict(target.state_dict())
        optimizer = torch.optim.Adam(online.parameters(), lr=config.lr)
        optimizer_fast = torch.optim.Adam(online_fast.parameters(), lr=config.lr,
                                          fused=True if fused_adam else None)
        a, b = reference.initial, fast.initial
        experience, experience_fast = [], []
        for index in range(8 if size == 512 else 32):
            action = rng.randrange(len(reference.actions))
            next_a, next_b = reference.step(a, action), fast.step(b, action)
            terminal = index % 4 == 3
            reward = 1.0 if terminal and index == 3 else -1.0
            experience.append((a, action, reward, next_a, terminal))
            experience_fast.append((b, action, reward, next_b, terminal))
            a, b = next_a, next_b
        for _ in range(4):
            logits = online([t[0] for t in experience])
            logits_fast = online_fast([t[0] for t in experience_fast])
            torch.testing.assert_close(logits, logits_fast, rtol=2e-5, atol=2e-6)
            assert torch.equal(logits.argmax(1), logits_fast.argmax(1))
            result = update(online, target, optimizer, experience, config.gamma)
            result_fast = update(online_fast, target_fast, optimizer_fast, experience_fast, config.gamma)
            torch.testing.assert_close(result, result_fast, rtol=2e-5, atol=2e-6)
            for p, q in zip(online.parameters(), online_fast.parameters()):
                torch.testing.assert_close(p.grad, q.grad, rtol=8e-4, atol=3e-7)
                torch.testing.assert_close(p, q, rtol=4e-5, atol=2e-6)
            target.load_state_dict(online.state_dict())
            target_fast.load_state_dict(online_fast.state_dict())
    print(f'Optimized passed on {device}: same states and terminals, logits, actions, '
          f'losses, gradients, and four Adam steps (fused={fused_adam}, matrix={matrix_pool}, '
          f'full-size width 14={full_size}).')


def check_published_rollout():
    from evaluate import Rollouts

    source = Path(__file__).with_name('data').joinpath('knuth-green-14.json')
    published = json.loads(source.read_text())['layers']
    initial = [tuple(pair) for layer in published[:7] for pair in layer]
    suffix = [tuple(pair) for layer in published[7:] for pair in layer]
    env = Simulator(14)
    state = env.prefix(initial)
    lookup = {}
    for pair in suffix:
        action = env.action_ids[pair]
        lookup[tuple(state.tolist())] = action
        state = env.step(state, action)

    class PrefixOracle(torch.nn.Module):
        def forward(self, states):
            q = torch.zeros((len(states), len(env.actions)))
            for index, state in enumerate(states):
                q[index, lookup[tuple(state.tolist())]] = 1
            return q

    runner = Rollouts(Config.thesis(14, 177), PrefixOracle(), torch.device('cpu'), 'reference', 177)
    runner.at_width(14)
    [result] = runner.batch([initial], 0.0, 100)
    assert result['valid'] and result['depth'] == 10
    assert result['comparators'] == initial + suffix
    print('Published-prefix harness passed with the known suffix and exhaustive verification.')


def check_fixed_prefixes():
    from evaluate import Rollouts, fixed_prefix

    class AdjacentPolicy(torch.nn.Module):
        def forward(self, states):
            q = torch.zeros((len(states), len(env.actions)))
            for index, state in enumerate(states):
                for wire in range(3):
                    action = env.action_ids[(wire, wire + 1)]
                    if not torch.equal(state, env.step(state, action)):
                        q[index, action] = 1
                        break
            return q

    runner = Rollouts(Config.thesis(4, 177), AdjacentPolicy(), torch.device('cpu'), 'reference', 177)
    runner.at_width(4)
    env = runner.simulator
    prefixes = list(product(env.actions, repeat=2))
    expected = runner.batch(prefixes, 0.0, 100)
    actual, distinct = fixed_prefix(runner, 5, False)
    assert actual == expected and distinct < len(prefixes)
    assert all(row['valid'] for row in actual)
    print('Fixed-prefix reuse preserves all ordered lists and independently verified successes.')


def check_historical_encoder(path):
    from benchmark import HistoricalEncoder

    config = Config.thesis(12, 177)
    env = Simulator(12)
    reference = QNetwork(config)
    target = QNetwork(config)
    target.load_state_dict(reference.state_dict())
    archived = HistoricalEncoder(config, path, reference)
    archived_target = HistoricalEncoder(config, path, target)
    state = env.initial
    examples = []
    for action in (7, 23, 35, 39, 15, 12, 59, 11):
        moved = env.step(state, action)
        examples.append((state, action, -1.0, moved, action == 11))
        state = moved
    states = [row[0] for row in examples]
    torch.testing.assert_close(reference(states), archived(states))
    ref_opt = torch.optim.Adam(reference.parameters(), lr=config.lr)
    old_opt = torch.optim.Adam(archived.parameters(), lr=config.lr)
    torch.testing.assert_close(update(reference, target, ref_opt, examples, config.gamma),
                               update(archived, archived_target, old_opt, examples, config.gamma))
    for expected, actual in zip(reference.parameters(), archived.parameters(), strict=True):
        torch.testing.assert_close(expected.grad, actual.grad)
        torch.testing.assert_close(expected, actual)
    print('Archived forward adapter agrees with reference logits, gradients and one matched Adam update.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--optimized', action='store_true')
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--fused-adam', action='store_true')
    parser.add_argument('--matrix-pool', action='store_true')
    parser.add_argument('--full-size', action='store_true', help='use 512-dimensional width-14 layers')
    parser.add_argument('--historical-module', type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(41)
    check_reference()
    check_published_rollout()
    check_fixed_prefixes()
    if args.optimized:
        check_optimized(torch.device(args.device), args.fused_adam, args.matrix_pool, args.full_size)
    if args.historical_module:
        check_historical_encoder(args.historical_module)
