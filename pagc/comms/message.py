"""Communication module: message head, gate, and Gumbel-Softmax discrete tokens.

Agents produce messages consisting of:
1. Discrete text tokens (via Gumbel-Softmax for differentiable training)
2. A continuous latent vector for gradient flow during training
3. A learned gate that decides whether to speak or stay silent
"""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class GumbelSoftmaxTokenizer(nn.Module):
    """Produces discrete token sequences via Gumbel-Softmax.

    During training, uses straight-through Gumbel-Softmax for differentiability.
    During evaluation, uses argmax.
    """

    def __init__(
        self,
        hidden_dim: int,
        vocab_size: int = 64,
        max_tokens: int = 8,
        temperature: float = 1.0,
        min_temperature: float = 0.1,
        anneal_rate: float = 1e-5,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.min_temperature = min_temperature
        self.anneal_rate = anneal_rate
        self._step = 0

        # Project hidden state to token logits for each position
        self.token_projector = nn.Linear(hidden_dim, max_tokens * vocab_size)

    def forward(
        self,
        hidden: torch.Tensor,
        hard: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden: (batch, hidden_dim)
            hard: whether to use straight-through (hard) Gumbel-Softmax
        Returns:
            tokens: (batch, max_tokens, vocab_size) one-hot or soft
            token_ids: (batch, max_tokens) argmax token indices
        """
        batch = hidden.size(0)
        logits = self.token_projector(hidden)  # (batch, max_tokens * vocab_size)
        logits = logits.view(batch, self.max_tokens, self.vocab_size)

        if self.training:
            tokens = F.gumbel_softmax(
                logits, tau=self.temperature, hard=hard, dim=-1
            )
        else:
            tokens = F.one_hot(logits.argmax(dim=-1), self.vocab_size).float()

        token_ids = logits.argmax(dim=-1)  # (batch, max_tokens)
        return tokens, token_ids

    def anneal_temperature(self) -> float:
        """Anneal the Gumbel temperature."""
        self._step += 1
        self.temperature = max(
            self.min_temperature,
            self.temperature * (1 - self.anneal_rate),
        )
        return self.temperature


class MessageHead(nn.Module):
    """Produces structured messages: discrete tokens + continuous latent."""

    def __init__(
        self,
        hidden_dim: int,
        latent_dim: int = 32,
        vocab_size: int = 64,
        max_tokens: int = 8,
        teammate_embed_dim: int = 32,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim

        # Input projection (hidden + teammate embedding)
        total_in = hidden_dim + teammate_embed_dim
        self.pre_project = nn.Sequential(
            nn.Linear(total_in, hidden_dim),
            nn.ReLU(),
        )

        # Discrete token generator
        self.tokenizer = GumbelSoftmaxTokenizer(
            hidden_dim=hidden_dim,
            vocab_size=vocab_size,
            max_tokens=max_tokens,
        )

        # Continuous latent generator
        self.latent_head = nn.Sequential(
            nn.Linear(hidden_dim, latent_dim),
            nn.Tanh(),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        teammate_embed: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            hidden: (batch, hidden_dim) from policy core
            teammate_embed: (batch, teammate_embed_dim) inferred teammate type
        Returns:
            tokens: (batch, max_tokens, vocab_size) Gumbel-Softmax one-hots
            token_ids: (batch, max_tokens) discrete token indices
            latent: (batch, latent_dim) continuous latent
        """
        combined = torch.cat([hidden, teammate_embed], dim=-1)
        h = self.pre_project(combined)
        tokens, token_ids = self.tokenizer(h)
        latent = self.latent_head(h)
        return tokens, token_ids, latent


class MessageGate(nn.Module):
    """Learned gating mechanism that decides whether to communicate.

    Outputs a scalar gate value ∈ [0, 1].
    During training, uses a soft sigmoid gate with budget loss.
    During eval, thresholds to hard on/off.
    """

    def __init__(
        self,
        hidden_dim: int,
        teammate_embed_dim: int = 32,
        threshold: float = 0.5,
    ):
        super().__init__()
        self.threshold = threshold
        self.gate_net = nn.Sequential(
            nn.Linear(hidden_dim + teammate_embed_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(
        self,
        hidden: torch.Tensor,
        teammate_embed: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            hidden: (batch, hidden_dim)
            teammate_embed: (batch, teammate_embed_dim)
        Returns:
            gate: (batch, 1) in [0, 1]
        """
        combined = torch.cat([hidden, teammate_embed], dim=-1)
        gate_logit = self.gate_net(combined)
        if self.training:
            return torch.sigmoid(gate_logit)
        else:
            return (torch.sigmoid(gate_logit) > self.threshold).float()


class MessageEncoder(nn.Module):
    """Encodes received messages into a fixed-size vector for the receiver.

    Handles both the discrete token sequence and the continuous latent.
    """

    def __init__(
        self,
        vocab_size: int = 64,
        max_tokens: int = 8,
        latent_dim: int = 32,
        embed_dim: int = 64,
        output_dim: int = 64,
    ):
        super().__init__()
        self.token_embed = nn.Embedding(vocab_size, embed_dim)
        self.token_encoder = nn.Sequential(
            nn.Linear(max_tokens * embed_dim, output_dim),
            nn.ReLU(),
        )
        self.latent_encoder = nn.Sequential(
            nn.Linear(latent_dim, output_dim),
            nn.ReLU(),
        )
        self.combine = nn.Sequential(
            nn.Linear(output_dim * 2, output_dim),
            nn.ReLU(),
        )
        self.output_dim = output_dim

    def forward(
        self,
        token_ids: torch.Tensor,
        latent: torch.Tensor,
        gate: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            token_ids: (batch, n_senders, max_tokens) or (batch, max_tokens)
            latent: (batch, n_senders, latent_dim) or (batch, latent_dim)
            gate: (batch, n_senders, 1) or (batch, 1)
        Returns:
            msg_embed: (batch, output_dim) aggregated message embedding
        """
        if token_ids.dim() == 2:
            token_ids = token_ids.unsqueeze(1)
            latent = latent.unsqueeze(1)
            gate = gate.unsqueeze(1)

        batch, n_senders, max_tok = token_ids.shape

        # Embed tokens
        tok_emb = self.token_embed(token_ids)  # (batch, n_senders, max_tok, embed)
        tok_emb = tok_emb.view(batch, n_senders, -1)
        tok_enc = self.token_encoder(tok_emb)  # (batch, n_senders, output_dim)

        # Encode latent
        lat_enc = self.latent_encoder(latent)  # (batch, n_senders, output_dim)

        # Combine
        combined = torch.cat([tok_enc, lat_enc], dim=-1)
        msg_per_sender = self.combine(combined)  # (batch, n_senders, output_dim)

        # Apply gate and aggregate (mean over senders)
        gated = msg_per_sender * gate  # (batch, n_senders, output_dim)
        msg_embed = gated.mean(dim=1)  # (batch, output_dim)

        return msg_embed
