"""Fused CUDA environment for scoring exact comparator successors."""

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def _union(a, b):
    return a | b


@triton.jit
def _count64(word):
    return libdevice.popc(word.to(tl.int32)) + libdevice.popc((word >> 32).to(tl.int32))


@triton.jit
def _observe(states, tasks, remaining, widths, counts, limits, pairs, costs, alt_goals,
             observations, legal, children, errors,
             CASES: tl.constexpr, PATTERNS: tl.constexpr, ACTIONS: tl.constexpr,
             BLOCK: tl.constexpr, DIRECTED: tl.constexpr, SORTED: tl.constexpr,
             LARGE_WORD: tl.constexpr, FIXED_TARGET: tl.constexpr, TWO_TARGETS: tl.constexpr):
    move = tl.program_id(0)
    batch = tl.program_id(1)
    idx = batch * ACTIONS + move
    task = tl.load(tasks + batch).to(tl.int32)
    width = tl.load(widths + task).to(tl.int32)
    examples = tl.load(counts + task).to(tl.int32)
    left = tl.load(pairs + 2 * move).to(tl.int32)
    right = tl.load(pairs + 2 * move + 1).to(tl.int32)
    budget = tl.load(remaining + batch).to(tl.int32)
    limit = tl.load(limits + task).to(tl.int32)
    row = tl.arange(0, BLOCK)
    active = row < examples
    current = tl.load(states + batch * CASES + row, row < CASES, 0)
    if LARGE_WORD:
        current = current.to(tl.uint64)
        one = tl.full((), 1, tl.uint64)
    else:
        current = current.to(tl.int32)
        one = tl.full((), 1, tl.int32)
    switch = ((current >> left) & ~(current >> right) & 1) == 1
    updated = current ^ tl.where(switch, (one << left) | (one << right), 0)
    tl.store(children + idx * CASES + row, updated, row < CASES)
    if SORTED:
        target = tl.load(costs + task * CASES + row, active, 0).to(current.dtype)
        if TWO_TARGETS:
            other = tl.load(alt_goals + task * CASES + row, active, 0).to(current.dtype)
        else:
            other = target
        delta = updated ^ target
        low = delta & (0 - delta)
        adjacent = (delta == (low | (low << 1))) & ((updated & low) != 0) & (target == other)
        # One adjacent inversion with a fixed target forces this comparison.
        # Each other mandatory endpoint must be served by a remaining gate.
        forced_left = tl.reduce(tl.where(adjacent, low, 0), 0, _union)
        must_rise_mask = tl.reduce(target & other & ~updated, 0, _union) & ~(forced_left << 1)
        must_fall_mask = tl.reduce(updated & ~(target | other), 0, _union) & ~forced_left
        if LARGE_WORD:
            now = tl.minimum(_count64(current ^ target), _count64(current ^ other))
            nxt = tl.minimum(_count64(delta), _count64(updated ^ other))
            must_rise = _count64(must_rise_mask)
            must_fall = _count64(must_fall_mask)
            forced_count = _count64(forced_left)
        else:
            now = tl.minimum(libdevice.popc(current ^ target), libdevice.popc(current ^ other))
            nxt = tl.minimum(libdevice.popc(delta), libdevice.popc(updated ^ other))
            must_rise = libdevice.popc(must_rise_mask)
            must_fall = libdevice.popc(must_fall_mask)
            forced_count = libdevice.popc(forced_left)
    else:
        table = costs + (task * CASES + row).to(tl.int64) * PATTERNS
        now = tl.load(table + current, active, 0).to(tl.int32)
        nxt = tl.load(table + updated, active, 0).to(tl.int32)
    worst = tl.max(nxt, 0)
    fails = tl.sum((nxt != 0).to(tl.int32), 0)
    changed = tl.sum((switch & active).to(tl.int32), 0)
    valid = (right < width) & (changed > 0)
    if FIXED_TARGET:
        # An ascending exchange cannot be undone after reaching a row's goal.
        valid = valid & (tl.sum((switch & active & (now == 0)).to(tl.int32), 0) == 0)
    if DIRECTED:
        valid = valid & (worst <= 2 * (budget - 1))
        now = tl.minimum(now, width)
        nxt = tl.minimum(nxt, width)
        worst = tl.minimum(worst, width)
    if SORTED:
        valid = valid & (forced_count + tl.maximum(must_rise, must_fall) < budget)
    tl.store(legal + idx, valid)
    tl.store(errors + idx, fails)
    divisor = examples.to(tl.float32)
    scaled = divisor * width
    current_mean = tl.sum(now, 0) / scaled
    next_mean = tl.sum(nxt, 0) / scaled
    current_fail = tl.sum((now != 0).to(tl.int32), 0) / divisor
    next_fail = fails / divisor
    new_worse = tl.sum((switch & (nxt > now)).to(tl.int32), 0) / divisor
    new_better = tl.sum((switch & (nxt < now)).to(tl.int32), 0) / divisor
    touched_correct = tl.sum((switch & active & (now == 0)).to(tl.int32), 0) / divisor
    axis = tl.arange(0, 32)
    value = tl.where(axis == 0, next_mean, 0.0)
    value = tl.where(axis == 1, next_fail, value)
    value = tl.where(axis == 2, current_mean - next_mean, value)
    value = tl.where(axis == 3, current_fail - next_fail, value)
    value = tl.where(axis == 4, changed / divisor, value)
    value = tl.where(axis == 5, worst / width, value)
    value = tl.where(axis == 6, current_mean, value)
    value = tl.where(axis == 7, current_fail, value)
    value = tl.where(axis == 8, budget / 12.0, value)
    value = tl.where(axis == 9, limit / 12.0, value)
    axis_width = tl.minimum(12, width) if SORTED else width
    value = tl.where(axis == 10, axis_width / 8.0, value)
    scale = width - 1
    value = tl.where(axis == 11, left / scale, value)
    value = tl.where(axis == 12, right / scale, value)
    value = tl.where(axis == 13, (right - left) / scale, value)
    value = tl.where(axis == 14, new_worse, value)
    value = tl.where(axis == 15, new_better, value)
    value = tl.where(axis == 16, touched_correct, value)
    tl.store(observations + idx * 17 + axis, value, axis < 17)


def observe(env, tasks, states, remaining):
    batch = len(tasks)
    device = states.device
    dims = (batch, env.actions)
    features = torch.empty((*dims, env.feature_count), device=device)
    valid = torch.empty(dims, device=device, dtype=torch.bool)
    whole_suffix = getattr(env, 'whole_suffix', False)
    large_word = whole_suffix and states.dtype == torch.int64
    child_dtype = states.dtype if whole_suffix else (torch.int32 if env.lut.shape[1] > 32768 else torch.int16)
    child = torch.empty((*dims, env.max_cases), device=device,
                        dtype=child_dtype)
    errors = torch.empty(dims, device=device, dtype=torch.int32)
    block = triton.next_power_of_2(env.max_cases)
    _observe[(env.actions, batch)](states.contiguous(), tasks, remaining, env.widths,
                                   env.denominator, env.steps, env.pairs, env.costs,
                                   getattr(env, 'second_target', env.costs),
                                   features, valid, child, errors,
                                   env.max_cases, 0 if whole_suffix else env.lut.shape[1], env.actions, block,
                                   env.directed, whole_suffix, large_word, getattr(env, 'fixed_target', False),
                                   getattr(env, 'two_targets', False),
                                   num_warps=4 if block >= 128 else 2)
    return features, valid, child, errors
