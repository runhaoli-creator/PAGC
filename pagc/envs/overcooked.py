"""Overcooked-AI environment wrapper."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pagc.envs.base import BaseEnvWrapper, EnvSpec, StepOutput


# Overcooked layout names for train/val/test splits
OVERCOOKED_LAYOUTS = {
    "train": ["cramped_room", "asymmetric_advantages", "coordination_ring"],
    "val": ["forced_coordination"],
    "test": ["counter_circuit_o_1order"],
}


class OvercookedWrapper(BaseEnvWrapper):
    """Wrapper for Overcooked-AI.

    Two agents cooperate to cook onion soups and deliver them.
    Requires tight coordination: one agent chops, another delivers.
    """

    def __init__(
        self,
        layout_name: str = "cramped_room",
        max_steps: int = 400,
        reward_shaping: bool = True,
        shaping_coef: float = 1.0,
        **kwargs,
    ):
        super().__init__("overcooked", **kwargs)
        self.layout_name = layout_name
        self.max_steps_per_ep = max_steps
        self.n_agents = 2
        self.agent_ids = ["agent_0", "agent_1"]
        self.reward_shaping = reward_shaping
        self.shaping_coef = shaping_coef

        if not hasattr(np, "Inf"):
            np.Inf = np.inf
        if not hasattr(np, "NINF"):
            np.NINF = -np.inf

        from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
        from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv

        self._mdp = OvercookedGridworld.from_layout_name(layout_name)
        self._env = OvercookedEnv.from_mdp(self._mdp, horizon=max_steps)
        self._state = None
        self._step_count = 0

        # Action space: 6 actions (N, S, E, W, STAY, INTERACT)
        action_dim = 6

        # Encode state as lossless state encoding
        dummy_state = self._mdp.get_standard_start_state()
        obs0, obs1 = self._featurize(dummy_state)
        obs_dim = obs0.shape[0]
        state_vec = self._state_to_vec(dummy_state)
        state_dim = state_vec.shape[0]

        self._spec = EnvSpec(
            n_agents=2,
            obs_dim=obs_dim,
            action_dim=action_dim,
            state_dim=state_dim,
            max_steps=max_steps,
            is_discrete=True,
            obs_shape=(obs_dim,),
            action_shape=(),
        )

    def _featurize(self, state) -> Tuple[np.ndarray, np.ndarray]:
        """Get agent observations via lossless encoding."""
        obs = self._mdp.lossless_state_encoding(state)
        # obs is a list of arrays per agent; flatten each
        obs0 = np.array(obs[0], dtype=np.float32).flatten()
        obs1 = np.array(obs[1], dtype=np.float32).flatten()
        return obs0, obs1

    def _state_to_vec(self, state) -> np.ndarray:
        """Get global state vector."""
        obs0, obs1 = self._featurize(state)
        return np.concatenate([obs0, obs1])

    def reset(self, seed: Optional[int] = None) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        self._env.reset()
        self._state = self._mdp.get_standard_start_state()
        self._step_count = 0

        obs0, obs1 = self._featurize(self._state)
        obs_dict = {"agent_0": obs0, "agent_1": obs1}
        return obs_dict, self.get_state()

    def step(self, actions: Dict[str, int]) -> StepOutput:
        from overcooked_ai_py.mdp.actions import Action

        # Overcooked step expects joint action as tuple of Action indices
        next_state, reward, done, info = self._env.step(
            (Action.INDEX_TO_ACTION[actions["agent_0"]],
             Action.INDEX_TO_ACTION[actions["agent_1"]])
        )
        self._state = next_state
        self._step_count += 1

        obs0, obs1 = self._featurize(self._state)
        obs_dict = {"agent_0": obs0, "agent_1": obs1}

        # Compute per-agent reward: sparse + optional shaped
        r0 = float(reward)
        r1 = float(reward)
        if self.reward_shaping and "shaped_r_by_agent" in info:
            shaped = info["shaped_r_by_agent"]
            r0 += self.shaping_coef * float(shaped[0])
            r1 += self.shaping_coef * float(shaped[1])

        rew_dict = {"agent_0": r0, "agent_1": r1}
        done_dict = {"agent_0": done, "agent_1": done}
        trunc_dict = {"agent_0": self._step_count >= self.max_steps_per_ep,
                      "agent_1": self._step_count >= self.max_steps_per_ep}

        return StepOutput(
            obs=obs_dict,
            state=self.get_state(),
            rewards=rew_dict,
            dones=done_dict,
            truncations=trunc_dict,
            infos={"agent_0": info, "agent_1": info},
        )

    def get_state(self) -> np.ndarray:
        if self._state is None:
            return np.zeros(self.spec.state_dim, dtype=np.float32)
        return self._state_to_vec(self._state)

    def get_state_summary(self, agent_id: str) -> str:
        if self._state is None:
            return f"Agent {agent_id}: game not started."
        state = self._state
        idx = 0 if agent_id == "agent_0" else 1
        player = state.players[idx]
        partner = state.players[1 - idx]

        summary = (
            f"Agent {agent_id} at {player.position}, "
            f"facing {player.orientation}, "
            f"holding {'nothing' if player.held_object is None else player.held_object.name}. "
            f"Partner at {partner.position}, "
            f"holding {'nothing' if partner.held_object is None else partner.held_object.name}. "
            f"Layout: {self.layout_name}. Step {self._step_count}/{self.max_steps_per_ep}."
        )
        return summary

    def get_avail_actions(self) -> Dict[str, np.ndarray]:
        return {
            aid: np.ones(self.spec.action_dim, dtype=np.float32)
            for aid in self.agent_ids
        }

    def close(self) -> None:
        pass
