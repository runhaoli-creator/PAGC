"""Weight initialization utilities for RL agents.

Implements orthogonal initialization following best practices from
PPO/MAPPO implementations (e.g., EPyMARL, CleanRL, MAPPO-official).
"""

from __future__ import annotations

import numpy as np
import torch.nn as nn


def orthogonal_init(module: nn.Module, gain: float = np.sqrt(2)) -> None:
    """Apply orthogonal initialization to a single layer.

    Args:
        module: nn.Linear, nn.GRU, nn.LSTM, etc.
        gain: scaling factor (sqrt(2) for ReLU, 1.0 for Tanh, 0.01 for policy head)
    """
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, (nn.GRU, nn.LSTM)):
        for name, param in module.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(param, gain=gain)
            elif "bias" in name:
                nn.init.zeros_(param)


def init_agent(agent: nn.Module) -> None:
    """Apply standard RL initialization to all layers of an agent.

    Convention:
    - Hidden layers (Linear + ReLU): gain = sqrt(2)
    - GRU/LSTM recurrent layers: gain = 1.0
    - Policy output (final action logits): gain = 0.01
    - Value output (final value head): gain = 1.0
    - LayerNorm: default init (weight=1, bias=0)
    """
    for name, module in agent.named_modules():
        if isinstance(module, (nn.GRU, nn.LSTM)):
            orthogonal_init(module, gain=1.0)
        elif isinstance(module, nn.Linear):
            # Identify the final action logit layer (small gain for exploration)
            if _is_action_output(name, agent):
                orthogonal_init(module, gain=0.01)
            elif _is_value_output(name, agent):
                orthogonal_init(module, gain=1.0)
            else:
                orthogonal_init(module, gain=np.sqrt(2))
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)


def _is_action_output(name: str, agent: nn.Module) -> bool:
    """Check if this is the final linear layer of the action head."""
    # The action head's final layer is typically action_head.net.<last_idx>
    if "action_head" not in name:
        return False
    # Check if it's the last Linear in the action_head.net Sequential
    if hasattr(agent, "action_head") and hasattr(agent.action_head, "net"):
        net = agent.action_head.net
        # Find the last Linear module index
        last_linear_idx = None
        for idx, mod in enumerate(net):
            if isinstance(mod, nn.Linear):
                last_linear_idx = idx
        if last_linear_idx is not None and name.endswith(f"net.{last_linear_idx}"):
            return True
    return False


def _is_value_output(name: str, agent: nn.Module) -> bool:
    """Check if this is the final linear layer of the critic/value head."""
    if "critic" not in name:
        return False
    if hasattr(agent, "critic") and hasattr(agent.critic, "net"):
        net = agent.critic.net
        last_linear_idx = None
        for idx, mod in enumerate(net):
            if isinstance(mod, nn.Linear):
                last_linear_idx = idx
        if last_linear_idx is not None and name.endswith(f"net.{last_linear_idx}"):
            return True
    return False
