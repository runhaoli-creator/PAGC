"""Four-term objective for PAGC:

(i)   Standard RL return (PPO clipped surrogate)
(ii)  Language grounding loss (cosine + token CE)
(iii) Counterfactual utility loss (message ablation impact)
(iv)  Adaptive budget loss (token count / speaking frequency penalty)
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PPOLoss(nn.Module):
    """Standard PPO clipped surrogate objective with value loss and entropy."""

    def __init__(
        self,
        clip_eps: float = 0.2,
        value_loss_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        use_clipped_value: bool = True,
    ):
        super().__init__()
        self.clip_eps = clip_eps
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef
        self._current_entropy_coef = entropy_coef  # May be dynamically updated
        self.max_grad_norm = max_grad_norm
        self.use_clipped_value = use_clipped_value

    def set_entropy_coef(self, coef: float) -> None:
        """Dynamically update entropy coefficient (for scheduling)."""
        self._current_entropy_coef = coef

    def forward(
        self,
        log_probs: torch.Tensor,        # (batch,)
        old_log_probs: torch.Tensor,     # (batch,)
        advantages: torch.Tensor,        # (batch,)
        values: torch.Tensor,            # (batch,)
        old_values: torch.Tensor,        # (batch,)
        returns: torch.Tensor,           # (batch,)
        entropy: torch.Tensor,           # (batch,)
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute PPO loss.

        Returns:
            total_loss: scalar
            info: dict of loss components for logging
        """
        # Policy loss (clipped surrogate)
        ratio = torch.exp(log_probs - old_log_probs)
        surr1 = ratio * advantages
        surr2 = torch.clamp(ratio, 1 - self.clip_eps, 1 + self.clip_eps) * advantages
        policy_loss = -torch.min(surr1, surr2).mean()

        # Value loss
        if self.use_clipped_value:
            value_pred_clipped = old_values + torch.clamp(
                values - old_values, -self.clip_eps, self.clip_eps
            )
            value_loss1 = (values - returns).pow(2)
            value_loss2 = (value_pred_clipped - returns).pow(2)
            value_loss = 0.5 * torch.max(value_loss1, value_loss2).mean()
        else:
            value_loss = 0.5 * (values - returns).pow(2).mean()

        # Entropy bonus
        entropy_loss = -entropy.mean()

        total = (
            policy_loss
            + self.value_loss_coef * value_loss
            + self._current_entropy_coef * entropy_loss
        )

        info = {
            "policy_loss": policy_loss.item(),
            "value_loss": value_loss.item(),
            "entropy": entropy.mean().item(),
            "approx_kl": (old_log_probs - log_probs).mean().item(),
            "clip_fraction": ((ratio - 1).abs() > self.clip_eps).float().mean().item(),
        }
        return total, info


class LanguageGroundingLoss(nn.Module):
    """Language grounding loss: cosine similarity + token-level CE.

    Unlike LangGround which only uses static embedding similarity,
    we also train with token-level cross-entropy where available,
    giving the agent a richer learning signal.
    """

    def __init__(
        self,
        cosine_weight: float = 1.0,
        token_ce_weight: float = 0.5,
        vocab_size: int = 64,
        ref_vocab_size: int = 30522,  # BERT vocab size
    ):
        super().__init__()
        self.cosine_weight = cosine_weight
        self.token_ce_weight = token_ce_weight

        # Optional: project agent tokens to reference token space for CE
        self.token_projector = nn.Linear(vocab_size, ref_vocab_size)

    def forward(
        self,
        msg_embedding: torch.Tensor,     # (batch, embed_dim) projected message
        ref_embedding: torch.Tensor,      # (batch, embed_dim) reference from LLM
        agent_tokens: torch.Tensor,       # (batch, max_tokens, vocab_size) soft tokens
        ref_token_ids: Optional[torch.Tensor] = None,  # (batch, max_tokens) ref token IDs
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute grounding loss.

        Args:
            msg_embedding: agent message projected to sentence embedding space
            ref_embedding: frozen LLM/sentence-encoder embedding of reference
            agent_tokens: Gumbel-Softmax soft token distribution
            ref_token_ids: reference tokenizer output for CE loss
        Returns:
            loss: scalar grounding loss
            info: component losses for logging
        """
        # (i) Cosine similarity loss (maximize -> minimize negative cosine)
        cosine_sim = F.cosine_similarity(msg_embedding, ref_embedding, dim=-1)
        cosine_loss = (1 - cosine_sim).mean()

        total = self.cosine_weight * cosine_loss
        info = {"cosine_sim": cosine_sim.mean().item(), "cosine_loss": cosine_loss.item()}

        # (ii) Token-level CE (where available)
        if ref_token_ids is not None and self.token_ce_weight > 0:
            batch, max_tokens, vocab = agent_tokens.shape
            # Project to reference vocabulary space
            token_logits = self.token_projector(agent_tokens)  # (B, T, ref_vocab)

            # Truncate or pad ref_token_ids to match max_tokens
            ref_len = ref_token_ids.size(1)
            if ref_len > max_tokens:
                ref_token_ids = ref_token_ids[:, :max_tokens]
            elif ref_len < max_tokens:
                pad = torch.zeros(
                    batch, max_tokens - ref_len,
                    dtype=torch.long, device=ref_token_ids.device
                )
                ref_token_ids = torch.cat([ref_token_ids, pad], dim=1)

            token_ce = F.cross_entropy(
                token_logits.view(-1, token_logits.size(-1)),
                ref_token_ids.view(-1),
                ignore_index=0,  # ignore padding
            )
            total = total + self.token_ce_weight * token_ce
            info["token_ce"] = token_ce.item()

        return total, info


class CounterfactualUtilityLoss(nn.Module):
    """Counterfactual utility loss.

    Measures whether masking an agent's message hurts teammates'
    action-value estimates or final return. Messages are rewarded
    for being *causally useful* rather than merely fluent.

    L_utility = -E[Q(s, a, m) - Q(s, a, m_masked)]

    If removing the message hurts (Q drops), the message was useful
    and should be encouraged.
    """

    def __init__(self, utility_weight: float = 1.0):
        super().__init__()
        self.utility_weight = utility_weight

    def forward(
        self,
        q_with_msg: torch.Tensor,      # (batch,) Q-value with communication
        q_without_msg: torch.Tensor,    # (batch,) Q-value with masked messages
        gate: torch.Tensor,             # (batch, 1) agent gate value
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute counterfactual utility loss.

        We want to maximize the gap (Q_with - Q_without), i.e., make messages
        more useful. Loss = -mean(gap) * gate (only for sent messages).

        Returns:
            loss: scalar
            info: dict
        """
        utility_gap = q_with_msg - q_without_msg  # positive = useful
        # Reward useful messages: minimize -gap when gate is open
        gate_sq = gate.squeeze(-1)
        loss = -(utility_gap * gate_sq).mean()

        info = {
            "utility_gap": utility_gap.mean().item(),
            "gate_mean": gate_sq.mean().item(),
            "utility_loss": loss.item(),
        }
        return self.utility_weight * loss, info


class AdaptiveBudgetLoss(nn.Module):
    """Adaptive budget loss: penalizes token count and speaking frequency.

    Trains the gate to stay silent when communication is redundant.

    Components:
    1. Token count penalty: penalizes using more tokens (entropy of token dist)
    2. Speaking frequency: penalizes the gate being open too often
    3. Channel capacity: optional bandwidth constraint
    """

    def __init__(
        self,
        gate_penalty_weight: float = 0.1,
        token_penalty_weight: float = 0.05,
        target_comm_rate: float = 0.5,
        max_tokens_per_step: int = 8,
    ):
        super().__init__()
        self.gate_penalty_weight = gate_penalty_weight
        self.token_penalty_weight = token_penalty_weight
        self.target_comm_rate = target_comm_rate
        self.max_tokens_per_step = max_tokens_per_step

    def forward(
        self,
        gate: torch.Tensor,          # (batch, 1)
        token_dist: torch.Tensor,    # (batch, max_tokens, vocab_size) soft tokens
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Compute budget loss.

        Returns:
            loss: scalar
            info: dict
        """
        gate_sq = gate.squeeze(-1)  # (batch,)

        # 1. Speaking frequency penalty
        # Penalize deviation from target communication rate
        comm_rate = gate_sq.mean()
        gate_penalty = (comm_rate - self.target_comm_rate).pow(2)

        # 2. Token usage penalty
        # Encourage sparse token usage (low entropy = fewer effective tokens)
        # token_dist is already a probability distribution from Gumbel-Softmax
        token_probs = token_dist.clamp(min=1e-8)  # avoid log(0), already softmax'd
        token_entropy = -(token_probs * token_probs.log()).sum(dim=-1)  # (batch, max_tokens)
        # Higher entropy = more tokens "used"; penalize
        token_count_proxy = token_entropy.mean()
        token_penalty = token_count_proxy

        total = (
            self.gate_penalty_weight * gate_penalty
            + self.token_penalty_weight * token_penalty
        )

        info = {
            "comm_rate": comm_rate.item(),
            "gate_penalty": gate_penalty.item(),
            "token_entropy": token_count_proxy.item(),
            "budget_loss": total.item(),
        }
        return total, info


class PAGCObjective(nn.Module):
    """Combined four-term PAGC objective.

    L = L_rl + alpha * L_ground + beta * L_utility + gamma * L_budget
    """

    def __init__(
        self,
        alpha: float = 1.0,   # grounding weight
        beta: float = 0.5,    # utility weight
        gamma: float = 0.1,   # budget weight
        clip_eps: float = 0.2,
        value_loss_coef: float = 0.5,
        entropy_coef: float = 0.01,
        cosine_weight: float = 1.0,
        token_ce_weight: float = 0.5,
        utility_weight: float = 1.0,
        gate_penalty_weight: float = 0.1,
        token_penalty_weight: float = 0.05,
        target_comm_rate: float = 0.5,
        vocab_size: int = 64,
    ):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma

        self.ppo_loss = PPOLoss(
            clip_eps=clip_eps,
            value_loss_coef=value_loss_coef,
            entropy_coef=entropy_coef,
        )
        self.grounding_loss = LanguageGroundingLoss(
            cosine_weight=cosine_weight,
            token_ce_weight=token_ce_weight,
            vocab_size=vocab_size,
        )
        self.utility_loss = CounterfactualUtilityLoss(
            utility_weight=utility_weight,
        )
        self.budget_loss = AdaptiveBudgetLoss(
            gate_penalty_weight=gate_penalty_weight,
            token_penalty_weight=token_penalty_weight,
            target_comm_rate=target_comm_rate,
        )

    def forward(
        self,
        # PPO inputs
        log_probs: torch.Tensor,
        old_log_probs: torch.Tensor,
        advantages: torch.Tensor,
        values: torch.Tensor,
        old_values: torch.Tensor,
        returns: torch.Tensor,
        entropy: torch.Tensor,
        # Grounding inputs
        msg_embedding: torch.Tensor,
        ref_embedding: torch.Tensor,
        agent_tokens: torch.Tensor,
        ref_token_ids: Optional[torch.Tensor] = None,
        # Utility inputs
        q_with_msg: Optional[torch.Tensor] = None,
        q_without_msg: Optional[torch.Tensor] = None,
        # Budget inputs
        gate: torch.Tensor = None,
        token_dist: torch.Tensor = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute full PAGC objective."""

        all_info = {}

        # (i) RL loss
        rl_loss, rl_info = self.ppo_loss(
            log_probs, old_log_probs, advantages, values, old_values, returns, entropy
        )
        all_info.update({f"rl/{k}": v for k, v in rl_info.items()})

        # (ii) Grounding loss
        ground_loss, ground_info = self.grounding_loss(
            msg_embedding, ref_embedding, agent_tokens, ref_token_ids
        )
        all_info.update({f"ground/{k}": v for k, v in ground_info.items()})

        # (iii) Utility loss
        if q_with_msg is not None and q_without_msg is not None:
            util_loss, util_info = self.utility_loss(
                q_with_msg, q_without_msg, gate
            )
            all_info.update({f"utility/{k}": v for k, v in util_info.items()})
        else:
            util_loss = torch.tensor(0.0, device=log_probs.device)

        # (iv) Budget loss
        if gate is not None and token_dist is not None:
            budget_loss, budget_info = self.budget_loss(gate, token_dist)
            all_info.update({f"budget/{k}": v for k, v in budget_info.items()})
        else:
            budget_loss = torch.tensor(0.0, device=log_probs.device)

        total = (
            rl_loss
            + self.alpha * ground_loss
            + self.beta * util_loss
            + self.gamma * budget_loss
        )

        all_info["total_loss"] = total.item()
        return total, all_info
