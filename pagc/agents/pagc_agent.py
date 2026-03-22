"""Full PAGC Agent: combines obs encoder, policy core, message head/gate,
teammate encoder, and action head into one module."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from pagc.agents.obs_encoder import ObsEncoder
from pagc.agents.policy_core import PolicyCore
from pagc.agents.action_head import ActionHead
from pagc.agents.critic import CentralizedCritic
from pagc.agents.teammate_encoder import TeammateEncoder
from pagc.comms.message import MessageHead, MessageGate, MessageEncoder


@dataclass
class AgentOutput:
    """Output from a single agent step."""
    action: torch.Tensor              # (batch,) action indices
    action_log_prob: torch.Tensor     # (batch,)
    action_entropy: torch.Tensor      # (batch,)
    tokens: torch.Tensor              # (batch, max_tokens, vocab_size)
    token_ids: torch.Tensor           # (batch, max_tokens)
    latent: torch.Tensor              # (batch, latent_dim)
    gate: torch.Tensor                # (batch, 1)
    hidden: torch.Tensor              # new hidden state
    teammate_embed: torch.Tensor      # (batch, teammate_embed_dim)


class PAGCAgent(nn.Module):
    """Partner-Adaptive Grounded Communication Agent.

    Architecture:
    1. ObsEncoder: raw obs -> obs embedding
    2. MessageEncoder: received msgs -> msg embedding
    3. TeammateEncoder: recent teammate behavior -> teammate embedding
    4. PolicyCore: [obs_emb, msg_emb, teammate_emb] -> hidden
       (feedforward by default; GRU/LSTM kept for backward compat)
    5. ActionHead: hidden -> action
    6. MessageHead: hidden + teammate_emb -> (tokens, latent)
    7. MessageGate: hidden + teammate_emb -> gate ∈ [0,1]
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        state_dim: int,
        n_agents: int,
        # Encoder dims
        obs_embed_dim: int = 128,
        msg_embed_dim: int = 64,
        teammate_embed_dim: int = 32,
        # Policy core
        hidden_dim: int = 128,
        rnn_type: str = "feedforward",
        # Message
        vocab_size: int = 64,
        max_tokens: int = 8,
        latent_dim: int = 32,
        # Teammate encoder
        teammate_window: int = 10,
        # Shared params
        share_params: bool = True,
    ):
        super().__init__()
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.n_agents = n_agents
        self.hidden_dim = hidden_dim
        self.share_params = share_params
        self.vocab_size = vocab_size
        self.max_tokens = max_tokens
        self.latent_dim = latent_dim
        self.teammate_embed_dim = teammate_embed_dim

        # ---- Observation Encoder ----
        self.obs_encoder = ObsEncoder(
            obs_dim=obs_dim,
            embed_dim=obs_embed_dim,
        )

        # ---- Message Encoder (for received messages) ----
        self.msg_encoder = MessageEncoder(
            vocab_size=vocab_size,
            max_tokens=max_tokens,
            latent_dim=latent_dim,
            output_dim=msg_embed_dim,
        )

        # ---- Teammate Encoder ----
        self.teammate_encoder = TeammateEncoder(
            obs_dim=obs_dim,
            action_dim=action_dim,
            msg_token_dim=max_tokens,
            vocab_size=vocab_size,
            embed_dim=teammate_embed_dim,
            window_size=teammate_window,
        )

        # ---- Policy Core (GRU/LSTM) ----
        core_input_dim = obs_embed_dim + msg_embed_dim + teammate_embed_dim
        self.policy_core = PolicyCore(
            input_dim=core_input_dim,
            hidden_dim=hidden_dim,
            rnn_type=rnn_type,
        )

        # ---- Action Head ----
        self.action_head = ActionHead(
            hidden_dim=hidden_dim,
            action_dim=action_dim,
        )

        # ---- Message Head ----
        self.message_head = MessageHead(
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            vocab_size=vocab_size,
            max_tokens=max_tokens,
            teammate_embed_dim=teammate_embed_dim,
        )

        # ---- Message Gate ----
        self.message_gate = MessageGate(
            hidden_dim=hidden_dim,
            teammate_embed_dim=teammate_embed_dim,
        )

        # ---- Centralized Critic (training only) ----
        self.critic = CentralizedCritic(
            state_dim=state_dim,
            hidden_dim=256,
        )

    def forward(
        self,
        obs: torch.Tensor,
        received_token_ids: torch.Tensor,
        received_latent: torch.Tensor,
        received_gate: torch.Tensor,
        teammate_actions: torch.Tensor,
        teammate_msgs: torch.Tensor,
        own_obs_history: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        avail_actions: Optional[torch.Tensor] = None,
        deterministic: bool = False,
        state: Optional[torch.Tensor] = None,
    ) -> AgentOutput:
        """
        Args:
            obs: (batch, obs_dim)
            received_token_ids: (batch, n_senders, max_tokens)
            received_latent: (batch, n_senders, latent_dim)
            received_gate: (batch, n_senders, 1)
            teammate_actions: (batch, window) recent teammate actions
            teammate_msgs: (batch, window, max_tokens) recent teammate messages
            own_obs_history: (batch, window, obs_dim) own recent obs
            hidden: previous RNN hidden state
            avail_actions: (batch, action_dim) mask
            deterministic: if True, greedy action selection
        """
        batch = obs.size(0)

        # 1. Encode observation
        obs_emb = self.obs_encoder(obs)  # (B, obs_embed_dim)

        # 2. Encode received messages
        msg_emb = self.msg_encoder(
            received_token_ids, received_latent, received_gate
        )  # (B, msg_embed_dim)

        # 3. Infer teammate type
        if teammate_actions.numel() > 0 and own_obs_history.size(1) > 0:
            teammate_emb = self.teammate_encoder(
                teammate_actions, teammate_msgs, own_obs_history
            )  # (B, teammate_embed_dim)
        else:
            teammate_emb = self.teammate_encoder.get_default_embed(batch, obs.device)

        # 4. Policy core
        core_input = torch.cat([obs_emb, msg_emb, teammate_emb], dim=-1)
        core_output, new_hidden = self.policy_core(core_input, hidden)

        # 5. Action
        action, log_prob, entropy = self.action_head(
            core_output, avail_actions, deterministic
        )

        # 6. Message generation (conditioned on teammate embedding)
        tokens, token_ids, latent = self.message_head(core_output, teammate_emb)

        # 7. Gate
        gate = self.message_gate(core_output, teammate_emb)

        return AgentOutput(
            action=action,
            action_log_prob=log_prob,
            action_entropy=entropy,
            tokens=tokens,
            token_ids=token_ids,
            latent=latent,
            gate=gate,
            hidden=new_hidden,
            teammate_embed=teammate_emb,
        )

    def compute_q_values(
        self,
        obs: torch.Tensor,
        received_token_ids: torch.Tensor,
        received_latent: torch.Tensor,
        received_gate: torch.Tensor,
        teammate_actions: torch.Tensor,
        teammate_msgs: torch.Tensor,
        own_obs_history: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute per-action logits used as Q-values in value decomposition."""
        batch = obs.size(0)
        obs_emb = self.obs_encoder(obs)
        msg_emb = self.msg_encoder(received_token_ids, received_latent, received_gate)

        if teammate_actions.numel() > 0 and own_obs_history.size(1) > 0:
            teammate_emb = self.teammate_encoder(
                teammate_actions, teammate_msgs, own_obs_history
            )
        else:
            teammate_emb = self.teammate_encoder.get_default_embed(batch, obs.device)

        core_input = torch.cat([obs_emb, msg_emb, teammate_emb], dim=-1)
        core_output, _ = self.policy_core(core_input, hidden)
        return self.action_head.net(core_output)

    def get_value(self, state: torch.Tensor) -> torch.Tensor:
        """Get centralized value estimate.

        Args:
            state: (batch, state_dim) global state
        Returns:
            value: (batch, 1)
        """
        return self.critic(state)

    def evaluate_actions(
        self,
        obs: torch.Tensor,
        received_token_ids: torch.Tensor,
        received_latent: torch.Tensor,
        received_gate: torch.Tensor,
        teammate_actions: torch.Tensor,
        teammate_msgs: torch.Tensor,
        own_obs_history: torch.Tensor,
        hidden: Optional[torch.Tensor] = None,
        avail_actions: Optional[torch.Tensor] = None,
        actions: Optional[torch.Tensor] = None,
        state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Evaluate actions for PPO update.

        Returns:
            log_prob, entropy, tokens, gate, new_hidden, latent
        """
        batch = obs.size(0)

        obs_emb = self.obs_encoder(obs)
        msg_emb = self.msg_encoder(received_token_ids, received_latent, received_gate)

        if teammate_actions.numel() > 0 and own_obs_history.size(1) > 0:
            teammate_emb = self.teammate_encoder(
                teammate_actions, teammate_msgs, own_obs_history
            )
        else:
            teammate_emb = self.teammate_encoder.get_default_embed(batch, obs.device)

        core_input = torch.cat([obs_emb, msg_emb, teammate_emb], dim=-1)
        core_output, new_hidden = self.policy_core(core_input, hidden)

        log_prob, entropy = self.action_head.evaluate_actions(
            core_output, actions, avail_actions
        )

        tokens, token_ids, latent = self.message_head(core_output, teammate_emb)
        gate = self.message_gate(core_output, teammate_emb)

        return log_prob, entropy, tokens, gate, new_hidden, latent
