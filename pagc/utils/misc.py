"""Shared utilities: seeding, device management, logging helpers."""

from __future__ import annotations

import os
import random
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set global RNG seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _cuda_is_usable(device_id: int = 0) -> bool:
    """Check if CUDA device is actually usable (correct arch/driver)."""
    try:
        dev = torch.device(f"cuda:{device_id}")
        # Try a small tensor operation to verify kernel availability
        t = torch.zeros(1, device=dev)
        _ = t + 1
        return True
    except RuntimeError:
        return False


def get_device(gpu_id: Optional[int] = None) -> torch.device:
    """Return a torch device, defaulting to cuda:0 if available and usable."""
    if gpu_id is not None and torch.cuda.is_available() and _cuda_is_usable(gpu_id):
        return torch.device(f"cuda:{gpu_id}")
    if torch.cuda.is_available() and _cuda_is_usable(0):
        return torch.device("cuda:0")
    return torch.device("cpu")


def count_parameters(model: torch.nn.Module) -> int:
    """Count trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def polyak_update(
    source: torch.nn.Module, target: torch.nn.Module, tau: float = 0.005
) -> None:
    """Soft-update target network parameters."""
    for sp, tp in zip(source.parameters(), target.parameters()):
        tp.data.copy_(tau * sp.data + (1.0 - tau) * tp.data)


def explained_variance(y_pred: np.ndarray, y_true: np.ndarray) -> float:
    """Compute explained variance ratio."""
    var_y = np.var(y_true)
    if var_y == 0:
        return float("nan")
    return 1 - np.var(y_true - y_pred) / var_y
