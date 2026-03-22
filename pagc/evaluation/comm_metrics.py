"""Communication analysis metrics.

Causal communication metrics:
- Return drop when messages are ablated
- Mutual information between message and hidden global state
- Teammate adaptation gain
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import mutual_info_score


def compute_message_state_mi(
    messages: np.ndarray,  # (N, max_tokens) token IDs
    states: np.ndarray,    # (N, state_dim) global states
    n_bins: int = 20,
) -> float:
    """Estimate mutual information between messages and global state.

    Discretizes the state space and computes MI with message tokens.

    Args:
        messages: token ID sequences
        states: global state vectors
        n_bins: number of bins for state discretization
    Returns:
        mi: estimated mutual information in nats
    """
    n = messages.shape[0]
    if n < 10:
        return 0.0

    # Flatten messages to a single integer per message (hash)
    msg_ids = []
    for i in range(n):
        msg_hash = hash(tuple(messages[i].tolist())) % 10000
        msg_ids.append(msg_hash)
    msg_ids = np.array(msg_ids)

    # Discretize state (use first principal component or mean)
    state_scalar = states.mean(axis=1)
    state_bins = np.digitize(state_scalar, np.linspace(
        state_scalar.min(), state_scalar.max(), n_bins
    ))

    # Compute MI
    mi = mutual_info_score(msg_ids, state_bins)
    return float(mi)


def compute_return_drop_on_ablation(
    returns_with_comm: List[float],
    returns_without_comm: List[float],
) -> Dict[str, float]:
    """Compute return drop when communication is ablated.

    Args:
        returns_with_comm: episodic returns with full communication
        returns_without_comm: episodic returns with messages zeroed
    Returns:
        dict with absolute and relative return drop
    """
    mean_with = np.mean(returns_with_comm)
    mean_without = np.mean(returns_without_comm)
    drop = mean_with - mean_without

    return {
        "return_with_comm": float(mean_with),
        "return_without_comm": float(mean_without),
        "absolute_drop": float(drop),
        "relative_drop_pct": float(drop / (abs(mean_with) + 1e-8) * 100),
    }


def compute_adaptation_gain(
    returns_self_play: float,
    returns_adhoc: List[float],
) -> Dict[str, float]:
    """Compute teammate adaptation gain.

    Measures how well the agent adapts to different unseen partners.

    Args:
        returns_self_play: return with self-play (same trained policy)
        returns_adhoc: returns with various unseen partner policies
    Returns:
        adaptation metrics
    """
    return {
        "self_play_return": float(returns_self_play),
        "mean_adhoc_return": float(np.mean(returns_adhoc)),
        "std_adhoc_return": float(np.std(returns_adhoc)),
        "adaptation_gap": float(returns_self_play - np.mean(returns_adhoc)),
        "best_adhoc_return": float(np.max(returns_adhoc)) if returns_adhoc else 0.0,
        "worst_adhoc_return": float(np.min(returns_adhoc)) if returns_adhoc else 0.0,
    }


def compute_bandwidth_efficiency(
    gate_values: np.ndarray,  # (N,) gate values per timestep
    token_counts: np.ndarray,  # (N,) effective tokens per message
    returns: np.ndarray,       # (N_episodes,) episodic returns
) -> Dict[str, float]:
    """Compute bandwidth efficiency metrics.

    Args:
        gate_values: per-timestep gate values
        token_counts: per-timestep token usage
        returns: per-episode returns
    Returns:
        bandwidth efficiency metrics
    """
    comm_rate = np.mean(gate_values > 0.5)
    mean_tokens = np.mean(token_counts)
    bits_per_step = comm_rate * mean_tokens * np.log2(max(gate_values.shape[0], 1))

    return {
        "comm_rate": float(comm_rate),
        "mean_tokens_per_msg": float(mean_tokens),
        "bits_per_step": float(bits_per_step),
        "return_per_bit": float(np.mean(returns) / max(bits_per_step, 1e-8)),
    }
