"""Base environment wrapper that provides a unified interface for all envs."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


@dataclass
class EnvSpec:
    """Environment specification."""
    n_agents: int
    obs_dim: int
    action_dim: int
    state_dim: int  # global state dim for CTDE
    max_steps: int
    is_discrete: bool = True
    obs_shape: Tuple[int, ...] = ()
    action_shape: Tuple[int, ...] = ()


@dataclass
class StepOutput:
    """Output from a single environment step."""
    obs: Dict[str, np.ndarray]          # agent_id -> obs
    state: np.ndarray                    # global state
    rewards: Dict[str, float]            # agent_id -> reward
    dones: Dict[str, bool]               # agent_id -> done
    truncations: Dict[str, bool]         # agent_id -> truncated
    infos: Dict[str, Dict[str, Any]]     # agent_id -> info


class BaseEnvWrapper(ABC):
    """Unified MARL environment interface.

    Wraps various cooperative environments into a consistent API:
    - Simultaneous actions (dict-based)
    - Global state access for CTDE training
    - Partial observability support
    - Structured state summaries for language grounding
    """

    def __init__(self, env_name: str, **kwargs):
        self.env_name = env_name
        self.agent_ids: List[str] = []
        self._spec: Optional[EnvSpec] = None

    @property
    def spec(self) -> EnvSpec:
        assert self._spec is not None, "Environment not initialized"
        return self._spec

    @abstractmethod
    def reset(self, seed: Optional[int] = None) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        """Reset and return (obs_dict, global_state)."""
        ...

    @abstractmethod
    def step(self, actions: Dict[str, int]) -> StepOutput:
        """Take simultaneous actions, return StepOutput."""
        ...

    @abstractmethod
    def get_state(self) -> np.ndarray:
        """Return the full global state vector."""
        ...

    @abstractmethod
    def get_state_summary(self, agent_id: str) -> str:
        """Return a structured text summary of the current state for agent_id.

        Used by the language grounding module to generate reference utterances.
        """
        ...

    @abstractmethod
    def get_avail_actions(self) -> Dict[str, np.ndarray]:
        """Return available actions mask per agent."""
        ...

    def close(self) -> None:
        pass

    def seed(self, s: int) -> None:
        pass
