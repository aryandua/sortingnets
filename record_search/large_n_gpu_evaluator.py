#!/usr/bin/env python3
"""Lazy loader and checked Python interface for the large-n CUDA evaluator."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.cpp_extension import load

from verifier import Comparator


@lru_cache(maxsize=1)
def load_extension() -> object:
    source_dir = Path(__file__).resolve().parent
    return load(
        name="sortingnets_large_n_eval_v1",
        sources=[
            str(source_dir / "large_n_eval.cpp"),
            str(source_dir / "large_n_eval_kernel.cu"),
        ],
        extra_cuda_cflags=["-O3", "--use_fast_math"],
        extra_cflags=["-O3"],
        verbose=False,
    )


def candidate_tensor(
    candidates: Sequence[Sequence[Comparator]],
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    values = np.asarray(candidates, dtype=np.uint8)
    if values.ndim != 3 or values.shape[2] != 2:
        raise ValueError("candidates must have shape [population, length, 2]")
    if np.any(values[:, :, 0] >= values[:, :, 1]):
        raise ValueError("candidate comparators must be normalized")
    return torch.as_tensor(values, device=device, dtype=torch.uint8)


def input_tensor(
    inputs: Sequence[int],
    device: torch.device | str = "cuda",
) -> torch.Tensor:
    values = np.asarray(inputs, dtype=np.uint64)
    if values.ndim != 1:
        raise ValueError("inputs must be one-dimensional")
    return torch.as_tensor(values, device=device, dtype=torch.uint64)


def evaluate(
    candidates: torch.Tensor, inputs: torch.Tensor
) -> torch.Tensor:
    extension = load_extension()
    return extension.evaluate(candidates.contiguous(), inputs.contiguous())
