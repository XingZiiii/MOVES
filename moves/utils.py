from __future__ import annotations

import random
from typing import Iterable

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set Python, NumPy, and Torch RNG seeds for reproducible experiments."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    """Resolve ``auto`` to CUDA when available, otherwise CPU."""

    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def l2_normalize(x: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
    """Normalize vectors along the last dimension with zero-safe clamping."""

    return x / x.norm(dim=-1, keepdim=True).clamp_min(eps)


def batched(iterable: Iterable[int], batch_size: int) -> Iterable[list[int]]:
    """Yield fixed-size batches from an iterable, plus a final short batch."""

    batch: list[int] = []
    for item in iterable:
        batch.append(item)
        if len(batch) >= batch_size:
            yield batch
            batch = []
    if batch:
        yield batch


def safe_div(numerator: float, denominator: float) -> float:
    """Return ``0.0`` instead of raising on non-positive denominators."""

    if denominator <= 0:
        return 0.0
    return float(numerator / denominator)
