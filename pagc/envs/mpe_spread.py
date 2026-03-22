"""PettingZoo MPE Simple Spread environment wrapper."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pagc.envs.base import BaseEnvWrapper, EnvSpec, StepOutput


class MPESpreadWrapper(BaseEnvWrapper):
    """Wrapper for PettingZoo MPE Simple Spread.

    In Simple Spread, N agents must cover N landmarks while avoiding collisions.
    Agents observe their own position/velocity + relative positions of landmarks
    and other agents (partial observability via observation radius).
    """

    def __init__(
        self,
        n_agents: int = 3,
        max_steps: int = 25,
        obs_radius: Optional[float] = None,
        continuous_actions: bool = False,
        **kwargs,
    ):
        super().__init__("mpe_spread", **kwargs)
        self.n_agents = n_agents
        self.max_steps = max_steps
        self.obs_radius = obs_radius
        self.continuous_actions = continuous_actions

        from pettingzoo.mpe import simple_spread_v3

        self._env = simple_spread_v3.parallel_env(
            N=n_agents,
            max_cycles=max_steps,
            continuous_actions=continuous_actions,
        )

        self._step_count = 0
        self.agent_ids = [f"agent_{i}" for i in range(n_agents)]

        # Probe dims from a reset
        obs, _ = self._env.reset()
        sample_obs = list(obs.values())[0]
        obs_dim = sample_obs.shape[0]

        # In simple spread, global state = concatenation of all obs
        state_dim = obs_dim * n_agents

        if continuous_actions:
            action_dim = 5  # dx, dy movement
        else:
            action_dim = 5  # no_action, left, right, down, up

        self._spec = EnvSpec(
            n_agents=n_agents,
            obs_dim=obs_dim,
            action_dim=action_dim,
            state_dim=state_dim,
            max_steps=max_steps,
            is_discrete=not continuous_actions,
            obs_shape=(obs_dim,),
            action_shape=(),
        )
        self._last_obs = obs
        self._last_raw_obs = obs

    def _apply_partial_obs(self, obs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """Optionally mask observations outside obs_radius."""
        if self.obs_radius is None:
            return obs
        # Simple approach: zero out relative positions beyond radius
        # The obs structure for simple_spread: [self_vel(2), self_pos(2), landmark_rel_pos(2*N), other_rel_pos(2*(N-1))]
        masked = {}
        for aid, o in obs.items():
            o = o.copy()
            # Positions of other entities start at index 4
            n_landmarks = self.n_agents
            for i in range(n_landmarks):
                start = 4 + 2 * i
                rel_pos = o[start:start + 2]
                if np.linalg.norm(rel_pos) > self.obs_radius:
                    o[start:start + 2] = 0.0
            n_others = self.n_agents - 1
            base = 4 + 2 * n_landmarks
            for i in range(n_others):
                start = base + 2 * i
                rel_pos = o[start:start + 2]
                if np.linalg.norm(rel_pos) > self.obs_radius:
                    o[start:start + 2] = 0.0
            masked[aid] = o
        return masked

    def reset(self, seed: Optional[int] = None) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        if seed is not None:
            obs, infos = self._env.reset(seed=seed)
        else:
            obs, infos = self._env.reset()
        self._step_count = 0

        # Map pettingzoo agent names to our standard names
        pz_agents = list(obs.keys())
        self._pz_to_pagc = {pz: pagc for pz, pagc in zip(pz_agents, self.agent_ids)}
        self._pagc_to_pz = {v: k for k, v in self._pz_to_pagc.items()}

        mapped_obs = {self._pz_to_pagc[k]: v for k, v in obs.items()}
        mapped_obs = self._apply_partial_obs(mapped_obs)
        self._last_obs = mapped_obs
        self._last_raw_obs = {self._pz_to_pagc[k]: v for k, v in obs.items()}
        return mapped_obs, self.get_state()

    def step(self, actions: Dict[str, int]) -> StepOutput:
        # Map back to pettingzoo agent names
        pz_actions = {}
        for pagc_id, action in actions.items():
            pz_id = self._pagc_to_pz[pagc_id]
            pz_actions[pz_id] = action

        obs, rewards, terminations, truncations, infos = self._env.step(pz_actions)
        self._step_count += 1

        mapped_obs = {self._pz_to_pagc.get(k, k): v for k, v in obs.items()}
        mapped_obs = self._apply_partial_obs(mapped_obs)

        self._last_obs = mapped_obs
        self._last_raw_obs = {self._pz_to_pagc.get(k, k): v for k, v in obs.items()}

        mapped_rewards = {self._pz_to_pagc.get(k, k): v for k, v in rewards.items()}
        mapped_dones = {self._pz_to_pagc.get(k, k): v for k, v in terminations.items()}
        mapped_truncs = {self._pz_to_pagc.get(k, k): v for k, v in truncations.items()}
        mapped_infos = {self._pz_to_pagc.get(k, k): v for k, v in infos.items()}

        # Fill in missing agents (already terminated)
        for aid in self.agent_ids:
            if aid not in mapped_obs:
                mapped_obs[aid] = np.zeros(self.spec.obs_dim, dtype=np.float32)
                mapped_rewards[aid] = 0.0
                mapped_dones[aid] = True
                mapped_truncs[aid] = True
                mapped_infos[aid] = {}
                self._last_raw_obs[aid] = np.zeros(self.spec.obs_dim, dtype=np.float32)

        return StepOutput(
            obs=mapped_obs,
            state=self.get_state(),
            rewards=mapped_rewards,
            dones=mapped_dones,
            truncations=mapped_truncs,
            infos=mapped_infos,
        )

    def get_state(self) -> np.ndarray:
        """Global state = concatenation of all raw (unmasked) observations."""
        raw = self._last_raw_obs
        parts = [raw.get(aid, np.zeros(self.spec.obs_dim, dtype=np.float32))
                 for aid in self.agent_ids]
        return np.concatenate(parts)

    def get_state_summary(self, agent_id: str) -> str:
        """Structured text summary for language grounding."""
        raw = self._last_raw_obs.get(agent_id, np.zeros(self.spec.obs_dim))
        # [self_vel(2), self_pos(2), landmark_rel_pos(2*N), other_rel_pos(2*(N-1))]
        vel = raw[0:2]
        pos = raw[2:4]
        summary_parts = [
            f"Agent {agent_id}: pos=({pos[0]:.2f},{pos[1]:.2f}), vel=({vel[0]:.2f},{vel[1]:.2f})."
        ]
        n_lm = self.n_agents
        for i in range(n_lm):
            lx, ly = raw[4 + 2 * i], raw[5 + 2 * i]
            summary_parts.append(f"Landmark {i} rel=({lx:.2f},{ly:.2f}).")
        base = 4 + 2 * n_lm
        others = [a for a in self.agent_ids if a != agent_id]
        for i, oid in enumerate(others):
            ox, oy = raw[base + 2 * i], raw[base + 2 * i + 1]
            summary_parts.append(f"{oid} rel=({ox:.2f},{oy:.2f}).")
        return " ".join(summary_parts)

    def get_avail_actions(self) -> Dict[str, np.ndarray]:
        """All 5 actions always available."""
        return {
            aid: np.ones(self.spec.action_dim, dtype=np.float32)
            for aid in self.agent_ids
        }

    def close(self) -> None:
        self._env.close()
