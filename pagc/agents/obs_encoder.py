"""Observation encoder: maps raw obs to a learned embedding."""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Tuple


class ObsEncoder(nn.Module):
    """MLP observation encoder.

    Maps raw observation vector to a fixed-size embedding.
    Supports optional layer normalization and residual connections.
    """

    def __init__(
        self,
        obs_dim: int,
        embed_dim: int = 128,
        hidden_dim: int = 128,
        n_layers: int = 2,
        use_layer_norm: bool = True,
        activation: str = "relu",
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.embed_dim = embed_dim

        act_fn = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}[activation]

        layers = []
        in_dim = obs_dim
        for i in range(n_layers):
            out_dim = hidden_dim if i < n_layers - 1 else embed_dim
            layers.append(nn.Linear(in_dim, out_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(out_dim))
            layers.append(act_fn())
            in_dim = out_dim

        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        Args:
            obs: (batch, obs_dim)
        Returns:
            embedding: (batch, embed_dim)
        """
        return self.net(obs)
