"""Level-Based Foraging environment wrapper."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from pagc.envs.base import BaseEnvWrapper, EnvSpec, StepOutput


class LBFWrapper(BaseEnvWrapper):
    """Wrapper for Level-Based Foraging (lbforaging).

    Agents cooperate to collect food items in a grid world.
    Food can only be collected if the sum of adjacent agent levels >= food level.
    """

    def __init__(
        self,
        n_agents: int = 2,
        n_food: int = 2,
        grid_size: int = 8,
        max_level: int = 2,
        max_steps: int = 50,
        sight: int = 8,
        force_coop: bool = True,
        reward_shaping: bool = True,
        shaping_coef: float = 0.1,
        **kwargs,
    ):
        super().__init__("lbf", **kwargs)
        self.n_agents = n_agents
        self.n_food = n_food
        self.grid_size = grid_size
        self.max_level = max_level
        self.max_steps_per_ep = max_steps
        self.sight = sight
        self.reward_shaping = reward_shaping
        self.shaping_coef = shaping_coef

        import lbforaging  # noqa: F401
        import gymnasium as gym

        env_id = (
            f"Foraging-{grid_size}x{grid_size}-{n_agents}p-{n_food}f"
            f"{'-coop' if force_coop else ''}-v3"
        )
        self._env = gym.make(env_id, max_episode_steps=max_steps, sight=sight)
        self.agent_ids = [f"agent_{i}" for i in range(n_agents)]

        # Probe observation space
        obs_sample, _ = self._env.reset()
        if isinstance(obs_sample, (list, tuple)):
            obs_dim = np.array(obs_sample[0]).shape[0]
        elif isinstance(obs_sample, np.ndarray) and obs_sample.ndim == 2:
            obs_dim = obs_sample.shape[1]
        else:
            obs_dim = np.array(obs_sample).shape[0]

        # Track previous distance for shaping
        self._prev_min_dist = None

        # LBF action space: 6 actions (NOOP, UP, DOWN, LEFT, RIGHT, LOAD)
        action_dim = 6
        state_dim = obs_dim * n_agents  # approximate global state

        self._spec = EnvSpec(
            n_agents=n_agents,
            obs_dim=obs_dim,
            action_dim=action_dim,
            state_dim=state_dim,
            max_steps=max_steps,
            is_discrete=True,
            obs_shape=(obs_dim,),
            action_shape=(),
        )
        self._last_obs_list: List[np.ndarray] = []
        self._step_count = 0

    def _parse_obs(self, obs) -> List[np.ndarray]:
        """Convert raw LBF obs (tuple/list/ndarray) to list of per-agent arrays."""
        if isinstance(obs, (tuple, list)):
            return [np.array(o, dtype=np.float32).flatten() for o in obs]
        elif isinstance(obs, np.ndarray):
            if obs.ndim == 2:
                return [obs[i].astype(np.float32) for i in range(obs.shape[0])]
            else:
                return [obs.astype(np.float32)]
        return [np.array(obs, dtype=np.float32).flatten()]

    def _compute_min_agent_food_dist(self, obs_list: List[np.ndarray]) -> float:
        """Estimate min distance from any agent to nearest visible food.

        LBF obs structure (per agent, with sight=grid_size):
          [agent_0_y, agent_0_x, agent_0_level, ..., food_0_y, food_0_x, food_0_level, ...]
        Each entity block = 3 values (y, x, level). Positions are grid coords.
        First n_agents blocks are agents, next n_food blocks are foods.
        """
        min_dist = float('inf')
        for agent_idx, obs in enumerate(obs_list):
            # Agent's own position is first 3 values: [y_self, x_self, level_self]
            agent_y, agent_x = obs[0], obs[1]
            # Food positions start after agent blocks
            food_start = self.n_agents * 3
            for f in range(self.n_food):
                fy = obs[food_start + f * 3]
                fx = obs[food_start + f * 3 + 1]
                fl = obs[food_start + f * 3 + 2]
                if fl > 0:  # food is visible
                    d = abs(agent_y - fy) + abs(agent_x - fx)  # Manhattan
                    min_dist = min(min_dist, d)
        return min_dist if min_dist < float('inf') else 0.0

    def reset(self, seed: Optional[int] = None) -> Tuple[Dict[str, np.ndarray], np.ndarray]:
        kwargs = {"seed": seed} if seed is not None else {}
        obs, info = self._env.reset(**kwargs)
        self._step_count = 0

        obs_list = self._parse_obs(obs)
        self._last_obs_list = obs_list
        self._prev_min_dist = self._compute_min_agent_food_dist(obs_list)

        obs_dict = {aid: obs_list[i] for i, aid in enumerate(self.agent_ids)}
        return obs_dict, self.get_state()

    def step(self, actions: Dict[str, int]) -> StepOutput:
        action_list = [actions[aid] for aid in self.agent_ids]
        action_arr = np.array(action_list)

        obs, rewards, terminated, truncated, infos = self._env.step(action_arr)
        self._step_count += 1

        obs_list = self._parse_obs(obs)
        self._last_obs_list = obs_list

        # Normalize rewards to a flat list of floats
        if isinstance(rewards, (list, tuple)):
            rewards = [float(r) for r in rewards]
        elif isinstance(rewards, np.ndarray):
            rewards = rewards.flatten().tolist()
        elif isinstance(rewards, (int, float, np.floating, np.integer)):
            rewards = [float(rewards)] * self.n_agents
        else:
            rewards = [0.0] * self.n_agents

        # Pad/truncate to n_agents
        while len(rewards) < self.n_agents:
            rewards.append(0.0)

        # Reward shaping: small bonus for getting closer to food
        if self.reward_shaping:
            cur_dist = self._compute_min_agent_food_dist(obs_list)
            if self._prev_min_dist is not None:
                dist_delta = self._prev_min_dist - cur_dist  # positive = got closer
                shaping_r = self.shaping_coef * dist_delta
                rewards = [r + shaping_r for r in rewards]
            self._prev_min_dist = cur_dist

        # Normalize terminated/truncated
        if isinstance(terminated, (bool, np.bool_)):
            terminated = [bool(terminated)] * self.n_agents
        elif isinstance(terminated, (list, tuple)):
            terminated = [bool(t) for t in terminated]
        elif isinstance(terminated, np.ndarray):
            terminated = terminated.flatten().tolist()
        if isinstance(truncated, (bool, np.bool_)):
            truncated = [bool(truncated)] * self.n_agents
        elif isinstance(truncated, (list, tuple)):
            truncated = [bool(t) for t in truncated]
        elif isinstance(truncated, np.ndarray):
            truncated = truncated.flatten().tolist()

        obs_dict = {aid: obs_list[i] for i, aid in enumerate(self.agent_ids)}
        rew_dict = {aid: float(rewards[i]) for i, aid in enumerate(self.agent_ids)}
        done_dict = {aid: bool(terminated[i]) for i, aid in enumerate(self.agent_ids)}
        trunc_dict = {aid: bool(truncated[i]) for i, aid in enumerate(self.agent_ids)}
        info_dict = {aid: {} for aid in self.agent_ids}

        return StepOutput(
            obs=obs_dict,
            state=self.get_state(),
            rewards=rew_dict,
            dones=done_dict,
            truncations=trunc_dict,
            infos=info_dict,
        )

    def get_state(self) -> np.ndarray:
        parts = []
        for i in range(self.n_agents):
            if i < len(self._last_obs_list):
                parts.append(self._last_obs_list[i].astype(np.float32))
            else:
                parts.append(np.zeros(self.spec.obs_dim, dtype=np.float32))
        return np.concatenate(parts)

    def get_state_summary(self, agent_id: str) -> str:
        idx = self.agent_ids.index(agent_id)
        obs = self._last_obs_list[idx] if idx < len(self._last_obs_list) else np.zeros(self.spec.obs_dim)
        # LBF obs is a flattened grid view with agent/food positions and levels
        summary = (
            f"Agent {agent_id} in {self.grid_size}x{self.grid_size} grid, "
            f"sight={self.sight}. "
            f"Obs features: {obs[:min(8, len(obs))].tolist()}. "
            f"Step {self._step_count}/{self.max_steps_per_ep}."
        )
        return summary

    def get_avail_actions(self) -> Dict[str, np.ndarray]:
        return {
            aid: np.ones(self.spec.action_dim, dtype=np.float32)
            for aid in self.agent_ids
        }

    def close(self) -> None:
        self._env.close()
