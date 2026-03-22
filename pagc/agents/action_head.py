"""Action head: maps policy core output to action distribution."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical


class ActionHead(nn.Module):
    """Maps hidden state to action logits and samples actions.

    Supports masking unavailable actions.
    """

    def __init__(
        self,
        hidden_dim: int,
        action_dim: int,
        hidden_layers: int = 1,
        hidden_size: int = 64,
    ):
        super().__init__()
        self.action_dim = action_dim

        layers = []
        in_dim = hidden_dim
        for _ in range(hidden_layers):
            layers.extend([nn.Linear(in_dim, hidden_size), nn.ReLU()])
            in_dim = hidden_size
        layers.append(nn.Linear(in_dim, action_dim))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        hidden: torch.Tensor,
        avail_actions: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden: (batch, hidden_dim)
            avail_actions: (batch, action_dim), 1=available, 0=masked
            deterministic: if True, take argmax
        Returns:
            action: (batch,) sampled action indices
            log_prob: (batch,) log probability of sampled action
            entropy: (batch,) entropy of the distribution
        """
        logits = self.net(hidden)

        if avail_actions is not None:
            # Mask unavailable actions with large negative value
            logits = logits.masked_fill(avail_actions == 0, -1e8)

        dist = Categorical(logits=logits)

        if deterministic:
            action = logits.argmax(dim=-1)
        else:
            action = dist.sample()

        log_prob = dist.log_prob(action)
        entropy = dist.entropy()

        return action, log_prob, entropy

    def evaluate_actions(
        self,
        hidden: torch.Tensor,
        actions: torch.Tensor,
        avail_actions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log_prob and entropy for given actions (for PPO update)."""
        logits = self.net(hidden)
        if avail_actions is not None:
            logits = logits.masked_fill(avail_actions == 0, -1e8)
        dist = Categorical(logits=logits)
        log_prob = dist.log_prob(actions)
        entropy = dist.entropy()
        return log_prob, entropy
