"""Critic networks for CTDE training."""

from __future__ import annotations

import torch
import torch.nn as nn


class CentralizedCritic(nn.Module):
    """Centralized value function that takes global state as input.

    Used during training for MAPPO-style CTDE.
    """

    def __init__(
        self,
        state_dim: int,
        hidden_dim: int = 256,
        n_layers: int = 2,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        layers = []
        in_dim = state_dim
        for i in range(n_layers):
            out_dim = hidden_dim
            layers.append(nn.Linear(in_dim, out_dim))
            if use_layer_norm:
                layers.append(nn.LayerNorm(out_dim))
            layers.append(nn.ReLU())
            in_dim = out_dim
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        """
        Args:
            state: (batch, state_dim) global state
        Returns:
            value: (batch, 1)
        """
        return self.net(state)


class QMIXMixer(nn.Module):
    """QMIX monotonic mixing network.

    Combines per-agent Q-values into a joint Q-value using a hypernetwork
    that enforces monotonicity (positive weights).
    """

    def __init__(
        self,
        n_agents: int,
        state_dim: int,
        mixing_embed_dim: int = 32,
        hypernet_embed_dim: int = 64,
    ):
        super().__init__()
        self.n_agents = n_agents
        self.mixing_embed_dim = mixing_embed_dim

        # Hypernetwork for W1: state -> (n_agents * mixing_embed_dim)
        self.hyper_w1 = nn.Sequential(
            nn.Linear(state_dim, hypernet_embed_dim),
            nn.ReLU(),
            nn.Linear(hypernet_embed_dim, n_agents * mixing_embed_dim),
        )
        # Hypernetwork for b1: state -> (mixing_embed_dim)
        self.hyper_b1 = nn.Linear(state_dim, mixing_embed_dim)

        # Hypernetwork for W2: state -> (mixing_embed_dim)
        self.hyper_w2 = nn.Sequential(
            nn.Linear(state_dim, hypernet_embed_dim),
            nn.ReLU(),
            nn.Linear(hypernet_embed_dim, mixing_embed_dim),
        )
        # Hypernetwork for b2: state -> 1
        self.hyper_b2 = nn.Sequential(
            nn.Linear(state_dim, mixing_embed_dim),
            nn.ReLU(),
            nn.Linear(mixing_embed_dim, 1),
        )

    def forward(
        self,
        agent_qs: torch.Tensor,
        state: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            agent_qs: (batch, n_agents) per-agent Q-values
            state: (batch, state_dim) global state
        Returns:
            q_total: (batch, 1) mixed Q-value
        """
        batch_size = agent_qs.size(0)

        # First layer
        w1 = torch.abs(self.hyper_w1(state))  # (batch, n_agents * embed)
        w1 = w1.view(batch_size, self.n_agents, self.mixing_embed_dim)
        b1 = self.hyper_b1(state).view(batch_size, 1, self.mixing_embed_dim)

        # agent_qs: (batch, 1, n_agents)
        hidden = torch.bmm(agent_qs.unsqueeze(1), w1) + b1  # (batch, 1, embed)
        hidden = torch.relu(hidden)

        # Second layer
        w2 = torch.abs(self.hyper_w2(state))  # (batch, embed)
        w2 = w2.view(batch_size, self.mixing_embed_dim, 1)
        b2 = self.hyper_b2(state).view(batch_size, 1, 1)

        q_total = torch.bmm(hidden, w2) + b2  # (batch, 1, 1)
        return q_total.squeeze(-1)  # (batch, 1)


class VDNMixer(nn.Module):
    """VDN: simply sums per-agent Q-values."""

    def forward(
        self,
        agent_qs: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return agent_qs.sum(dim=-1, keepdim=True)
