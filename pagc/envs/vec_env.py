"""Environment factory and vectorized wrapper."""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple, Any

import numpy as np

from pagc.envs.base import BaseEnvWrapper, StepOutput


def make_env(env_name: str, **kwargs) -> BaseEnvWrapper:
    """Factory function to create environments."""
    if env_name == "mpe_spread":
        from pagc.envs.mpe_spread import MPESpreadWrapper
        return MPESpreadWrapper(**kwargs)
    elif env_name == "lbf":
        from pagc.envs.lbf import LBFWrapper
        return LBFWrapper(**kwargs)
    elif env_name == "overcooked":
        from pagc.envs.overcooked import OvercookedWrapper
        return OvercookedWrapper(**kwargs)
    else:
        raise ValueError(f"Unknown environment: {env_name}")


class VectorizedEnv:
    """Vectorized environment wrapper for parallel rollout collection.

    Manages multiple independent copies of the same environment.
    """

    def __init__(self, env_name: str, n_envs: int, **env_kwargs):
        self.n_envs = n_envs
        self.envs = [make_env(env_name, **env_kwargs) for _ in range(n_envs)]
        self.spec = self.envs[0].spec
        self.agent_ids = self.envs[0].agent_ids

    def reset(self, seed: Optional[int] = None) -> Tuple[
        Dict[str, np.ndarray],  # stacked obs: agent_id -> (n_envs, obs_dim)
        np.ndarray,             # stacked states: (n_envs, state_dim)
    ]:
        all_obs: Dict[str, list] = {aid: [] for aid in self.agent_ids}
        all_states = []

        for i, env in enumerate(self.envs):
            s = seed + i if seed is not None else None
            obs, state = env.reset(seed=s)
            for aid in self.agent_ids:
                all_obs[aid].append(obs[aid])
            all_states.append(state)

        stacked_obs = {aid: np.stack(all_obs[aid]) for aid in self.agent_ids}
        stacked_states = np.stack(all_states)
        return stacked_obs, stacked_states

    def step(self, actions: Dict[str, np.ndarray]) -> Tuple[
        Dict[str, np.ndarray],   # obs
        np.ndarray,              # states
        Dict[str, np.ndarray],   # rewards
        Dict[str, np.ndarray],   # dones
        Dict[str, np.ndarray],   # truncations
        List[Dict[str, Any]],    # infos
    ]:
        all_obs = {aid: [] for aid in self.agent_ids}
        all_states = []
        all_rewards = {aid: [] for aid in self.agent_ids}
        all_dones = {aid: [] for aid in self.agent_ids}
        all_truncs = {aid: [] for aid in self.agent_ids}
        all_infos = []

        for i, env in enumerate(self.envs):
            env_actions = {aid: int(actions[aid][i]) for aid in self.agent_ids}
            result = env.step(env_actions)

            # Auto-reset on done
            all_done = all(result.dones.values()) or all(result.truncations.values())
            if all_done:
                obs, state = env.reset()
                for aid in self.agent_ids:
                    all_obs[aid].append(obs[aid])
                all_states.append(state)
            else:
                for aid in self.agent_ids:
                    all_obs[aid].append(result.obs[aid])
                all_states.append(result.state)

            for aid in self.agent_ids:
                all_rewards[aid].append(result.rewards[aid])
                all_dones[aid].append(result.dones[aid])
                all_truncs[aid].append(result.truncations[aid])
            all_infos.append(result.infos)

        return (
            {aid: np.stack(all_obs[aid]) for aid in self.agent_ids},
            np.stack(all_states),
            {aid: np.array(all_rewards[aid], dtype=np.float32) for aid in self.agent_ids},
            {aid: np.array(all_dones[aid], dtype=bool) for aid in self.agent_ids},
            {aid: np.array(all_truncs[aid], dtype=bool) for aid in self.agent_ids},
            all_infos,
        )

    def get_avail_actions(self) -> Dict[str, np.ndarray]:
        all_avail = {aid: [] for aid in self.agent_ids}
        for env in self.envs:
            avail = env.get_avail_actions()
            for aid in self.agent_ids:
                all_avail[aid].append(avail[aid])
        return {aid: np.stack(all_avail[aid]) for aid in self.agent_ids}

    def get_state_summaries(self) -> Dict[str, List[str]]:
        summaries = {aid: [] for aid in self.agent_ids}
        for env in self.envs:
            for aid in self.agent_ids:
                summaries[aid].append(env.get_state_summary(aid))
        return summaries

    def close(self) -> None:
        for env in self.envs:
            env.close()
