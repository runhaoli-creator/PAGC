"""Logging utilities for PAGC."""

from __future__ import annotations

import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch


def setup_logger(
    name: str,
    log_dir: str,
    level: int = logging.INFO,
) -> logging.Logger:
    """Create a file+console logger."""
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    fmt = logging.Formatter(
        "[%(asctime)s] %(name)s %(levelname)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    fh = logging.FileHandler(os.path.join(log_dir, f"{name}.log"))
    fh.setFormatter(fmt)
    logger.addHandler(fh)

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    return logger


class MetricsTracker:
    """Tracks and saves scalar metrics over training."""

    def __init__(self, log_dir: str):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.history: Dict[str, list] = {}

    def log(self, step: int, metrics: Dict[str, float]) -> None:
        for k, v in metrics.items():
            if k not in self.history:
                self.history[k] = []
            self.history[k].append({"step": step, "value": v})

    def save(self, filename: str = "metrics.json") -> None:
        path = self.log_dir / filename
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)

    def get_latest(self, key: str) -> Optional[float]:
        if key in self.history and len(self.history[key]) > 0:
            return self.history[key][-1]["value"]
        return None


def save_checkpoint(
    state: Dict[str, Any],
    filepath: str,
    is_best: bool = False,
) -> None:
    """Save a training checkpoint."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, filepath)
    if is_best:
        best_path = str(filepath).replace(".pt", "_best.pt")
        torch.save(state, best_path)


def load_checkpoint(filepath: str, device: torch.device) -> Dict[str, Any]:
    """Load a checkpoint."""
    return torch.load(filepath, map_location=device, weights_only=False)
