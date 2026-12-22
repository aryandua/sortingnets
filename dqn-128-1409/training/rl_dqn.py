"""Batched Double DQN and matched-budget search for exact repair contracts."""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch import nn


class Repairs:
    feature_count = 17

    def __init__(self, path, device):
        self.device = device
        self.fast_observe = None
        self.meta = json.loads(path.with_suffix('.json').read_text())
        with np.load(path.with_suffix('.npz')) as arrays:
            costs, lut, pairs = (arrays[name] for name in ('costs', 'lut', 'pairs'))
            packed = bool(arrays.get('packed', False))
            self.directed = bool(arrays.get('directed', False))
        self.tasks = len(self.meta)
        self.actions = len(pairs)
        self.max_cases = max(len(task['cases']) for task in self.meta)
        self.steps = torch.tensor([len(task['teacher']) for task in self.meta], device=device)
        self.guide_steps = torch.tensor([len(task.get('guide', task['teacher'])) for task in self.meta], device=device)
        self.pairs = torch.as_tensor(pairs, device=device)
        self.action_ids = torch.arange(self.actions, device=device)
        self.lut = torch.as_tensor(lut, dtype=torch.long, device=device)
        self.lut_cpu = lut
        self.rows = torch.arange(self.max_cases, device=device)
        widths = torch.tensor([len(task['wires']) for task in self.meta], device=device)
        self.widths = widths
        self.denominator = torch.tensor([len(task['cases']) for task in self.meta], device=device)
        self.max_steps = max(len(task['teacher']) for task in self.meta)
        cases = np.zeros((self.tasks, self.max_cases), dtype=np.int64)
        packed_cost = costs if packed else np.zeros((self.tasks, self.max_cases, lut.shape[1]), dtype=np.uint8)
        trace = np.zeros((self.tasks, self.max_steps + 1, self.max_cases), dtype=np.int64)
        for i, task in enumerate(self.meta):
            observed = np.array(task['cases'])
            cases[i, :len(observed)] = observed
            if not packed:
                packed_cost[i, :len(observed)] = costs[i, observed]
            trace[i, 0] = cases[i]
            for step, action in enumerate(task.get('guide', task['teacher']), 1):
                trace[i, step] = lut[action, trace[i, step - 1]]
        self.initial = torch.as_tensor(cases, device=device)
        self.costs = torch.as_tensor(packed_cost, device=device)
        self.trace = torch.as_tensor(trace, device=device)

    def observe(self, tasks, state, remaining):
        if self.fast_observe is not None:
            return self.fast_observe(self, tasks, state, remaining)
        width = self.widths[tasks]
        divisor = self.denominator[tasks, None]
        child = self.lut[self.action_ids[None, :, None], state[:, None, :]]
        now = self.costs[tasks[:, None], self.rows[None, :], state]
        nxt = self.costs[tasks[:, None, None], self.rows[None, None, :], child]
        changed = child != state[:, None, :]
        valid = (self.pairs[None, :, 1] < width[:, None]) & changed.any(dim=2)
        worst = nxt.amax(2)
        if self.directed:
            # A gate corrects at most two bits of any particular reachable row.
            valid &= worst <= 2 * (remaining[:, None] - 1)
            now = torch.minimum(now, width[:, None].to(now.dtype))
            nxt = torch.minimum(nxt, width[:, None, None].to(nxt.dtype))
        current_mean = now.sum(1, dtype=torch.float32)[:, None] / (divisor * width[:, None])
        next_mean = nxt.sum(2, dtype=torch.float32) / (divisor * width[:, None])
        current_fail = now.ne(0).sum(1, dtype=torch.float32)[:, None] / divisor
        fail_count = nxt.ne(0).sum(2, dtype=torch.int32)
        next_fail = fail_count / divisor
        left, right = self.pairs.unbind(1)
        scale = width[:, None] - 1
        features = torch.stack(torch.broadcast_tensors(
            next_mean, next_fail, current_mean - next_mean, current_fail - next_fail,
            changed.sum(2, dtype=torch.float32) / divisor,
            nxt.amax(2) / width[:, None], current_mean, current_fail,
            remaining[:, None] / 12, self.steps[tasks, None] / 12,
            width[:, None] / 8,
            left[None] / scale, right[None] / scale, (right - left)[None] / scale,
            (changed & (nxt > now[:, None])).sum(2, dtype=torch.float32) / divisor,
            (changed & (nxt < now[:, None])).sum(2, dtype=torch.float32) / divisor,
            (changed & (now[:, None] == 0)).sum(2, dtype=torch.float32) / divisor,
        ), dim=2)
        return features, valid, child, fail_count

    def reset_batch(self, batch, curriculum):
        tasks = torch.randint(self.tasks, (batch,), device=self.device)
        counts = self.steps[tasks]
        guide = self.guide_steps[tasks]
        partial = torch.rand(batch, device=self.device) < curriculum
        start = (torch.rand(batch, device=self.device) * (guide - 1)).long() * partial
        # Include reproducibly solvable curriculum episodes and shorter attempts.
        full = torch.rand(batch, device=self.device) < torch.where(partial, .88, .40)
        budget = torch.where(start.gt(0), guide, counts) - start - (~full).long()
        return tasks, self.trace[tasks, start], budget, start

    def child_signature(self, action, image, _task):
        return self.lut_cpu[action, image].tobytes()

    def solution_signature(self, path, task):
        image = np.arange(1 << len(self.meta[task]['wires']), dtype=np.int32)
        for action in path:
            image = self.lut_cpu[action, image]
        return image.tobytes()


class QNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(Repairs.feature_count, 96), nn.SiLU(),
                                     nn.Linear(96, 64), nn.SiLU())
        self.head = nn.Sequential(nn.Linear(192, 96), nn.SiLU(), nn.Linear(96, 1))

    def forward(self, features, valid):
        encoded = self.encoder(features)
        mask = valid.unsqueeze(2)
        average = (encoded * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp_min(1)
        maximum = encoded.masked_fill(~mask, -100).amax(1, keepdim=True)
        shared = torch.cat((average, maximum), dim=2).expand(-1, features.shape[1], -1)
        return self.head(torch.cat((encoded, shared), dim=2)).squeeze(2).masked_fill(~valid, -100)


class Replay:
    def __init__(self, capacity, env):
        self.capacity = capacity
        self.size = self.cursor = 0
        device = env.device
        matrix = (capacity, env.actions, env.feature_count)
        actions = (capacity, env.actions)
        self.features = torch.empty(matrix, dtype=torch.float16, device=device)
        self.following = torch.empty_like(self.features)
        self.valid = torch.empty(actions, dtype=torch.bool, device=device)
        self.next_valid = torch.empty_like(self.valid)
        self.actions = torch.empty(capacity, dtype=torch.long, device=device)
        self.rewards = torch.empty(capacity, device=device)
        self.done = torch.empty(capacity, dtype=torch.bool, device=device)
        self.buffers = (self.features, self.valid, self.actions, self.rewards, self.done,
                        self.following, self.next_valid)

    def add(self, *batch):
        count = len(batch[0])
        end = self.cursor + count
        indices = torch.arange(self.cursor, end, device=self.features.device) % self.capacity
        for buffer, data in zip(self.buffers, batch, strict=True):
            buffer[indices] = data.to(buffer.dtype)
        self.cursor = end % self.capacity
        self.size = min(self.size + count, self.capacity)

    def sample(self, batch):
        indices = torch.randint(self.size, (batch,), device=self.features.device)
        return tuple(buffer[indices] for buffer in self.buffers)


def train(args, env, model):
    target = QNetwork().to(env.device)
    target.load_state_dict(model.state_dict())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    replay = Replay(max(args.batch_env * 2, args.replay), env)
    indices = torch.arange(args.batch_env, device=env.device)
    tasks, state, remaining, teacher_step = env.reset_batch(args.batch_env, .55)
    first_attempt = teacher_step.eq(0)
    full_budget = remaining.eq(env.steps[tasks])
    obs, valid, child, fail_count = env.observe(tasks, state, remaining)
    metrics = torch.zeros(5, device=env.device)
    recent_loss = torch.zeros((), device=env.device)
    current_paths = torch.full((args.batch_env, env.max_steps), -1, dtype=torch.long, device=env.device)
    discoveries = torch.full((env.tasks, env.max_steps), -1, dtype=torch.long, device=env.device)
    path_length = torch.zeros_like(tasks)
    best_by_task = torch.empty(env.tasks, dtype=torch.long, device=env.device)
    best_lengths = torch.full_like(best_by_task, env.max_steps + 1)
    begin = monotonic()
    log = []
    for update in range(1, args.updates + 1):
        progress = (update - 1) / max(args.updates - 1, 1)
        epsilon = max(.09, .65 - .8 * progress)
        curriculum = max(.18, .56 - .45 * progress)
        with torch.no_grad():
            greedy = model(obs, valid).argmax(1)
            random = torch.rand_like(valid, dtype=torch.float32).masked_fill(~valid, -1).argmax(1)
            action = torch.where(torch.rand(args.batch_env, device=env.device) < epsilon, random, greedy)
            current_paths[indices, path_length] = action
            acted = valid[indices, action]
            chosen = obs[indices, action]
            following = child[indices, action]
            steps_left = remaining - 1
            next_obs, next_valid, next_child, next_fail_count = env.observe(tasks, following, steps_left)
            solved = fail_count[indices, action].eq(0) & acted
            done = solved | steps_left.le(0) | ~next_valid.any(1) | ~acted
            reward = -.045 + .24 * chosen[:, 2] + .16 * chosen[:, 3]
            reward = torch.where(solved, 1.25, torch.where(done, -.35, reward))
            replay.add(obs, valid, action, reward, done, next_obs, next_valid)
            reduced = first_attempt & ~full_budget
            metrics += torch.stack((done.sum(), solved.sum(), (done & reduced).sum(),
                                    (solved & reduced).sum(), (~acted).sum()))
            best_by_task.fill_(-1)
            priority = (env.max_steps - path_length) * args.batch_env + indices
            improved = solved & reduced & (path_length + 1 < best_lengths[tasks])
            best_by_task.scatter_reduce_(0, tasks, torch.where(improved, priority, -1),
                                         reduce='amax', include_self=True)
            has_improvement = best_by_task >= 0
            best_lengths = torch.where(has_improvement, env.max_steps + 1 - best_by_task // args.batch_env,
                                       best_lengths)
            discoveries = torch.where(best_by_task[:, None] >= 0,
                                      current_paths[best_by_task.clamp_min(0) % args.batch_env], discoveries)
            current_paths.masked_fill_(done[:, None], -1)
            path_length = torch.where(done, 0, path_length + 1)

            # Generate replacements in a fixed-size GPU batch and select resets on-device.
            new_tasks, new_state, new_budget, new_start = env.reset_batch(args.batch_env, curriculum)
            tasks = torch.where(done, new_tasks, tasks)
            state = torch.where(done[:, None], new_state, following)
            remaining = torch.where(done, new_budget, steps_left)
            first_attempt = torch.where(done, new_start.eq(0), first_attempt)
            full_budget = torch.where(done, new_budget.eq(env.steps[new_tasks]), full_budget)
            reset_parts = env.observe(tasks, state, remaining)
            next_parts = (next_obs, next_valid, next_child, next_fail_count)
            obs, valid, child, fail_count = (
                torch.where(done.view(-1, *([1] * (reset.ndim - 1))), reset, next_part)
                for reset, next_part in zip(reset_parts, next_parts, strict=True)
            )

        if replay.size >= args.batch_train:
            cur, cur_valid, act, reward, done, nex, nex_valid = replay.sample(args.batch_train)
            estimate = model(cur.float(), cur_valid).gather(1, act[:, None]).squeeze(1)
            with torch.no_grad():
                nex = nex.float()
                next_action = model(nex, nex_valid).argmax(1, keepdim=True)
                next_value = target(nex, nex_valid).gather(1, next_action).squeeze(1)
                expect = reward + .97 * torch.where(done, 0.0, next_value)
            loss = nn.functional.smooth_l1_loss(estimate, expect, reduction='none')
            loss = (loss * cur_valid.gather(1, act[:, None]).squeeze(1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            recent_loss += loss.detach()
            if update % 100 == 0:
                target.load_state_dict(model.state_dict())

        if update % args.log_every == 0 or update == args.updates:
            ended, solved, short, short_solved, stalled = map(int, metrics.tolist())
            interval = update - (log[-1]['updates'] if log else 0)
            event = dict(updates=update, transitions=update * args.batch_env,
                         elapsed=round(monotonic() - begin, 3), epsilon=round(epsilon, 4),
                         episodes=ended, solved=solved, reduced_budget_episodes=short,
                         reduced_budget_solved=short_solved, no_legal_move=stalled,
                         loss=round(float(recent_loss) / interval, 5),
                         distinct_short_solutions=int((discoveries[:, 0] >= 0).sum()))
            print(json.dumps(event), flush=True)
            log.append(event)
            metrics.zero_()
            recent_loss.zero_()
            temporary = args.output.with_suffix('.tmp')
            paths = {i: [x for x in row if x >= 0] for i, row in enumerate(discoveries.tolist())
                     if row[0] >= 0}
            torch.save(dict(model=model.state_dict(), seed=args.seed, updates=update, log=log,
                            discoveries=paths), temporary)
            temporary.replace(args.output)


@torch.inference_mode()
def search(env, model, method, beam_width, slack, task_indices, max_solutions):
    # All methods score the same legal successors of each visited state. The beam
    # prunes identical reachable images, since those have identical futures.
    winners, stats, running = [], Counter(), []
    device = env.device
    begin = monotonic()
    for task in task_indices:
        meta = env.meta[task]
        budget = len(meta['teacher']) - 1 + slack
        running.append(dict(task=task, budget=budget, paths=[()], visited=set(),
                            images=env.initial[task, None], expanded=0, moves=0,
                            fewest=len(meta['cases'])))

    while running:
        task_ids = torch.cat([torch.full((len(t['paths']),), t['task'], device=device) for t in running])
        states = torch.cat([t['images'] for t in running])
        steps = torch.cat([torch.full((len(t['paths']),), t['budget'] - len(t['paths'][0]), device=device)
                           for t in running])
        obs, valid, child, failures = env.observe(task_ids, states, steps)
        heuristic = -obs[:, :, 1] - .25 * obs[:, :, 0] + .005 * obs[:, :, 4]
        if method == 'dqn':
            scores = model(obs, valid)
        elif method == 'hybrid':
            scores = model(obs, valid) + .75 * heuristic
        else:
            scores = heuristic
        scores = scores.masked_fill(~valid, -100)
        # Transfer one round as a group instead of synchronizing per task.
        valid_cpu = valid.cpu().numpy()
        fail_cpu = failures.cpu().numpy()
        score_cpu = scores.cpu().numpy()
        state_cpu = states.cpu().numpy()
        active = []
        offset = 0
        for t in running:
            width = len(t['paths'])
            end = offset + width
            depth = len(t['paths'][0])
            t['expanded'] += width
            t['moves'] += int(valid_cpu[offset:end].sum())
            candidates = np.argwhere(valid_cpu[offset:end])
            candidates[:, 0] += offset
            order = np.argsort(-score_cpu[candidates[:, 0], candidates[:, 1]], kind='stable')
            following, keep = [], []
            examples = len(env.meta[t['task']]['cases'])
            for row, action in candidates[order]:
                state_key = env.child_signature(action, state_cpu[row, :examples], t['task'])
                if state_key in t['visited']:
                    continue
                t['visited'].add(state_key)
                path = (*t['paths'][row - offset], int(action))
                following.append(path)
                keep.append((row, action))
                t['fewest'] = min(t['fewest'], int(fail_cpu[row, action]))
                if fail_cpu[row, action] == 0 or len(keep) == beam_width:
                    break
            if keep and fail_cpu[keep[-1]] == 0:
                action_ids = following[-1]
                task = t['task']
                saved = len(env.meta[task]['teacher']) - len(action_ids)
                stats['solved'] += 1
                stats['saved'] += saved
                if max_solutions == 1:
                    winners.append(dict(task=task, actions=action_ids, saved=saved))
                else:
                    # Equal-size rewrites can affect unseen rows differently after
                    # changes elsewhere in the parent. Preserve these alternatives.
                    seen_functions = set()
                    ranked_moves = candidates[order]
                    for row, action in ranked_moves[fail_cpu[ranked_moves[:, 0], ranked_moves[:, 1]] == 0]:
                        path = (*t['paths'][row - offset], int(action))
                        signature = env.solution_signature(path, task)
                        if signature in seen_functions:
                            continue
                        seen_functions.add(signature)
                        winners.append(dict(task=task, actions=path, saved=saved))
                        if len(seen_functions) == max_solutions:
                            break
            elif keep and depth + 1 < t['budget']:
                t['paths'] = following
                rows, actions = zip(*keep, strict=True)
                t['images'] = child[torch.as_tensor(rows, device=device), torch.as_tensor(actions, device=device)]
                active.append(t)
                offset = end
                continue
            stats['expanded'] += t['expanded']
            stats['legal_moves'] += t['moves']
            stats['unsatisfied'] += t['fewest']
            offset = end
        running = active
    return dict(method=method, beam=beam_width, slack=slack, tasks=len(task_indices), solved=stats['solved'],
                saved=stats['saved'], expanded=stats['expanded'], legal_moves=stats['legal_moves'],
                unsatisfied_patterns=stats['unsatisfied'],
                seconds=round(monotonic() - begin, 3), winners=winners)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seed', type=int, default=29417)
    p.add_argument('--fast', action='store_true', help='Fuse comparator evaluation on CUDA')
    p.add_argument('--routing', action='store_true', help='Allow the dataset output routings')
    sub = p.add_subparsers(dest='command', required=True)
    t = sub.add_parser('train')
    t.add_argument('dataset', type=Path)
    t.add_argument('output', type=Path)
    t.add_argument('--updates', type=int, default=3500)
    t.add_argument('--batch-env', type=int, default=256)
    t.add_argument('--batch-train', type=int, default=512)
    t.add_argument('--replay', type=int, default=32_768)
    t.add_argument('--lr', type=float, default=.00035)
    t.add_argument('--log-every', type=int, default=250)
    t.add_argument('--resume', type=Path, help='Initialize the policy from a prior training run')
    e = sub.add_parser('eval')
    e.add_argument('dataset', type=Path)
    e.add_argument('output', type=Path)
    e.add_argument('--checkpoint', type=Path)
    e.add_argument('--beam', type=int, nargs='+', default=[1, 8])
    e.add_argument('--slack', type=int, default=0, choices=(0, 1),
                   help='Use the original size for a benchmark of recovering a known solution')
    e.add_argument('--chunk', type=int, default=160)
    e.add_argument('--max-solutions', type=int, default=1)
    e.add_argument('--methods', nargs='+', choices=('dqn', 'greedy', 'hybrid'), default=['dqn', 'greedy'])
    args = p.parse_args()
    torch.manual_seed(args.seed)
    if args.device == 'cpu':
        torch.set_num_threads(1)
    if args.device == 'cuda':
        torch.set_float32_matmul_precision('high')
    env = Repairs(args.dataset, torch.device(args.device))
    if args.routing:
        if args.fast:
            p.error('The fused evaluator does not support alternate output routing')
        from rl_routed import observe
        with np.load(args.dataset.with_suffix('.npz')) as data:
            env.routings = torch.as_tensor(data['routings'], dtype=torch.int64, device=env.device)
        env.fast_observe = observe
    if args.fast:
        if args.device != 'cuda':
            p.error('The fused evaluator requires CUDA')
        from rl_cuda import observe
        env.fast_observe = observe
    model = QNetwork().to(env.device)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    print(json.dumps(dict(device=args.device, tasks=env.tasks, cases=env.max_cases, seed=args.seed)), flush=True)
    if args.command == 'train':
        if args.resume:
            checkpoint = torch.load(args.resume, map_location=env.device, weights_only=True)
            model.load_state_dict(checkpoint['model'])
        train(args, env, model)
        return
    if {'dqn', 'hybrid'}.intersection(args.methods):
        if args.checkpoint is None:
            p.error('DQN evaluation requires --checkpoint')
        ckpt = torch.load(args.checkpoint, map_location=env.device, weights_only=True)
        model.load_state_dict(ckpt['model'])
    model.eval()
    results = []
    for width in args.beam:
        for method in args.methods:
            comparison = dict(method=method, beam=width, slack=args.slack, winners=[])
            for offset in range(0, env.tasks, args.chunk):
                task_indices = range(offset, min(offset + args.chunk, env.tasks))
                batch = search(env, model, method, width, args.slack, task_indices, args.max_solutions)
                comparison['winners'].extend(batch['winners'])
                for field in ('tasks', 'solved', 'saved', 'expanded', 'legal_moves', 'unsatisfied_patterns', 'seconds'):
                    comparison[field] = comparison.get(field, 0) + batch[field]
            comparison['seconds'] = round(comparison['seconds'], 3)
            results.append(comparison)
            args.output.write_text(json.dumps(results, indent=2) + '\n')
            print(json.dumps({k: v for k, v in comparison.items() if k != 'winners'}), flush=True)


if __name__ == '__main__':
    main()
