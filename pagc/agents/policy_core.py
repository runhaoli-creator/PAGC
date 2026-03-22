"""Policy core: feedforward (default) or recurrent (GRU/LSTM)."""

from __future__ import annotations

import torch
import torch.nn as nn
from typing import Optional, Tuple


class PolicyCore(nn.Module):
    """Policy core: feedforward MLP or recurrent GRU/LSTM.

    Feedforward mode (default) avoids the train/eval hidden-state mismatch
    that plagues GRU when PPO updates use ``hidden=None`` on shuffled
    mini-batches.  The feedforward variant uses two residual-connected
    linear layers with LayerNorm, similar to CommNet's integration layers.

    Recurrent mode is kept for backward compatibility but should only be used
    when the training loop properly stores and replays hidden states during
    the PPO update (not currently the case in MAPPOTrainer).
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 128,
        rnn_type: str = "feedforward",  # "feedforward", "gru", or "lstm"
        n_layers: int = 1,
        use_layer_norm: bool = True,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.rnn_type = rnn_type
        self.n_layers = n_layers

        if rnn_type == "feedforward":
            # Two-layer MLP with residual connection and LayerNorm
            self.ff = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim),
            )
            self.ff2 = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.LayerNorm(hidden_dim),
            )
        else:
            RNN = nn.GRU if rnn_type == "gru" else nn.LSTM
            self.rnn = RNN(
                input_size=input_dim,
                hidden_size=hidden_dim,
                num_layers=n_layers,
                batch_first=True,
            )
            # LayerNorm on GRU output stabilizes hidden representations
            self.layer_norm = nn.LayerNorm(hidden_dim) if use_layer_norm else nn.Identity()

    def forward(
        self,
        x: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Args:
            x: (batch, input_dim) or (batch, seq_len, input_dim)
            hidden: previous hidden state (ignored in feedforward mode)
        Returns:
            output: (batch, hidden_dim)
            new_hidden: updated hidden state (None for feedforward)
        """
        if self.rnn_type == "feedforward":
            # Handle both 2D and 3D inputs
            if x.dim() == 3:
                x = x.squeeze(1)
            h = self.ff(x)       # (batch, hidden_dim)
            h = h + self.ff2(h)  # residual connection
            return h, None

        # --- Recurrent path (GRU / LSTM) ---
        squeeze = False
        if x.dim() == 2:
            x = x.unsqueeze(1)  # (batch, 1, input_dim)
            squeeze = True

        if hidden is None:
            hidden = self._init_hidden(x.size(0), x.device)

        output, new_hidden = self.rnn(x, hidden)
        output = self.layer_norm(output)

        if squeeze:
            output = output.squeeze(1)

        return output, new_hidden

    def _init_hidden(self, batch_size: int, device: torch.device):
        if self.rnn_type == "gru":
            return torch.zeros(
                self.n_layers, batch_size, self.hidden_dim, device=device
            )
        else:
            return (
                torch.zeros(self.n_layers, batch_size, self.hidden_dim, device=device),
                torch.zeros(self.n_layers, batch_size, self.hidden_dim, device=device),
            )

    def get_init_hidden(self, batch_size: int, device: torch.device):
        """Public method to get initial hidden state."""
        if self.rnn_type == "feedforward":
            return None
        return self._init_hidden(batch_size, device)
