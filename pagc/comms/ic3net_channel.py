"""IC3Net-style differentiable communication channel."""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, Tuple


class IC3NetCommChannel(nn.Module):
    """IC3Net-inspired differentiable communication.

    Each agent broadcasts a continuous message vector and a gating signal.
    Messages are aggregated via attention-weighted sum.
    This complements the discrete token channel with a fully differentiable path.
    """

    def __init__(
        self,
        hidden_dim: int,
        msg_dim: int = 64,
        n_agents: int = 3,
        use_attention: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.msg_dim = msg_dim
        self.n_agents = n_agents
        self.use_attention = use_attention

        # Message encoding
        self.msg_encoder = nn.Sequential(
            nn.Linear(hidden_dim, msg_dim),
            nn.Tanh(),
        )

        # IC3Net-style gate: determines whether to communicate
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim, 1),
            nn.Sigmoid(),
        )

        if use_attention:
            self.query_proj = nn.Linear(hidden_dim, msg_dim)
            self.key_proj = nn.Linear(msg_dim, msg_dim)

    def forward(
        self,
        hiddens: torch.Tensor,
        agent_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hiddens: (batch, n_agents, hidden_dim)
            agent_mask: (batch, n_agents) 1=alive, 0=dead
        Returns:
            comm_input: (batch, n_agents, msg_dim) aggregated messages
            gates: (batch, n_agents, 1) communication gates
        """
        batch, n, _ = hiddens.shape

        # Generate messages and gates
        msgs = self.msg_encoder(hiddens)  # (batch, n, msg_dim)
        gates = self.gate_net(hiddens)     # (batch, n, 1)

        gated_msgs = msgs * gates          # (batch, n, msg_dim)

        if self.use_attention:
            queries = self.query_proj(hiddens)  # (batch, n, msg_dim)
            keys = self.key_proj(gated_msgs)    # (batch, n, msg_dim)

            # Attention: (batch, n, n)
            attn = torch.bmm(queries, keys.transpose(1, 2)) / (self.msg_dim ** 0.5)

            # Mask self-attention (no self-message)
            self_mask = torch.eye(n, device=hiddens.device).bool().unsqueeze(0)
            attn = attn.masked_fill(self_mask, -1e8)

            if agent_mask is not None:
                sender_mask = agent_mask.unsqueeze(1).expand(-1, n, -1)
                attn = attn.masked_fill(sender_mask == 0, -1e8)

            attn = torch.softmax(attn, dim=-1)
            comm_input = torch.bmm(attn, gated_msgs)  # (batch, n, msg_dim)
        else:
            # Simple mean aggregation (excluding self)
            total = gated_msgs.sum(dim=1, keepdim=True) - gated_msgs  # (batch, n, msg_dim)
            comm_input = total / max(n - 1, 1)

        return comm_input, gates
