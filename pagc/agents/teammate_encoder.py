"""Teammate encoder: infers online teammate type embedding.

Conditions message generation on an inferred partner identity,
enabling the same local state to produce different messages for
different unseen partners (ad-hoc teaming).
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn


class TeammateEncoder(nn.Module):
    """Infers a teammate type embedding from recent joint experience.

    Processes a sliding window of:
    - Teammate's observed actions
    - Teammate's received/sent messages (token ids)
    - Agent's own observations (to contextualize)

    Outputs a fixed-size teammate embedding that conditions message generation.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        msg_token_dim: int = 8,  # max_tokens
        vocab_size: int = 64,
        embed_dim: int = 32,
        hidden_dim: int = 64,
        window_size: int = 10,
        n_teammates: int = 1,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.window_size = window_size
        self.n_teammates = n_teammates

        # Encode teammate actions
        self.action_embed = nn.Embedding(action_dim, 16)

        # Encode received message tokens
        self.msg_embed = nn.Embedding(vocab_size, 16)
        self.msg_reducer = nn.Linear(msg_token_dim * 16, 32)

        # Encode own observation context
        self.obs_encoder = nn.Linear(obs_dim, 32)

        # Per-timestep feature: action_embed + msg_embed + obs_context
        timestep_dim = 16 + 32 + 32  # = 80

        # Temporal encoder (GRU over the window)
        self.temporal_encoder = nn.GRU(
            input_size=timestep_dim,
            hidden_size=hidden_dim,
            batch_first=True,
        )

        # Project to teammate embedding
        self.output_proj = nn.Sequential(
            nn.Linear(hidden_dim, embed_dim),
            nn.Tanh(),
        )

        # Running buffer for online inference
        self._buffer_actions: list = []
        self._buffer_msgs: list = []
        self._buffer_obs: list = []

    def forward(
        self,
        teammate_actions: torch.Tensor,
        teammate_msgs: torch.Tensor,
        own_obs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            teammate_actions: (batch, window, [n_teammates]) action indices
            teammate_msgs: (batch, window, [n_teammates,] max_tokens) token ids
            own_obs: (batch, window, obs_dim) own observations
        Returns:
            teammate_embed: (batch, embed_dim)
        """
        batch = teammate_actions.size(0)
        window = teammate_actions.size(1)

        # Average over teammates if multiple
        if teammate_actions.dim() == 3 and teammate_actions.size(2) > 1:
            # (batch, window, n_teammates) -> mean embed
            act_emb = self.action_embed(teammate_actions)  # (B, W, N, 16)
            act_emb = act_emb.mean(dim=2)  # (B, W, 16)
        elif teammate_actions.dim() == 3:
            act_emb = self.action_embed(teammate_actions.squeeze(-1))
        else:
            act_emb = self.action_embed(teammate_actions)  # (B, W, 16)

        # Message embeddings
        if teammate_msgs.dim() == 4:
            # (batch, window, n_teammates, max_tokens) -> mean over teammates
            msg_emb = self.msg_embed(teammate_msgs)  # (B, W, N, T, 16)
            msg_emb = msg_emb.mean(dim=2)  # (B, W, T, 16)
        else:
            msg_emb = self.msg_embed(teammate_msgs)  # (B, W, T, 16)

        msg_emb = msg_emb.view(batch, window, -1)  # (B, W, T*16)
        msg_enc = self.msg_reducer(msg_emb)  # (B, W, 32)

        # Observation context
        obs_enc = self.obs_encoder(own_obs)  # (B, W, 32)

        # Concatenate per-timestep features
        timestep_feats = torch.cat([act_emb, msg_enc, obs_enc], dim=-1)  # (B, W, 80)

        # Temporal encoding
        _, hidden = self.temporal_encoder(timestep_feats)  # (1, B, hidden)
        hidden = hidden.squeeze(0)  # (B, hidden)

        return self.output_proj(hidden)  # (B, embed_dim)

    def get_default_embed(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Return a zero teammate embedding (used at start of episode)."""
        return torch.zeros(batch_size, self.embed_dim, device=device)
