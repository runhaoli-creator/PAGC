"""Rollout buffer for collecting and storing multi-agent trajectories."""

from __future__ import annotations

from typing import Dict, Generator, List, Optional, Tuple

import numpy as np
import torch


class MultiAgentRolloutBuffer:
    """Stores rollout data for multiple agents and computes advantages.

    Handles the additional communication data (tokens, latents, gates)
    alongside standard RL trajectory data.
    """

    def __init__(
        self,
        buffer_size: int,
        n_envs: int,
        n_agents: int,
        obs_dim: int,
        state_dim: int,
        action_dim: int,
        max_tokens: int = 8,
        vocab_size: int = 64,
        latent_dim: int = 32,
        teammate_window: int = 10,
        sentence_embed_dim: int = 384,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: torch.device = torch.device("cpu"),
    ):
        self.buffer_size = buffer_size
        self.n_envs = n_envs
        self.n_agents = n_agents
        self.obs_dim = obs_dim
        self.state_dim = state_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device
        self.max_tokens = max_tokens
        self.vocab_size = vocab_size
        self.latent_dim = latent_dim
        self.teammate_window = teammate_window
        self.sentence_embed_dim = sentence_embed_dim

        total = buffer_size * n_envs
        n_others = max(n_agents - 1, 1)  # at least 1 to avoid zero-dim arrays

        # Per-agent data (indexed by agent)
        self.obs = np.zeros((total, n_agents, obs_dim), dtype=np.float32)
        self.actions = np.zeros((total, n_agents), dtype=np.int64)
        self.rewards = np.zeros((total, n_agents), dtype=np.float32)
        self.dones = np.zeros((total, n_agents), dtype=bool)
        self.log_probs = np.zeros((total, n_agents), dtype=np.float32)
        self.values = np.zeros((total, n_agents), dtype=np.float32)

        # Global state
        self.states = np.zeros((total, state_dim), dtype=np.float32)

        # Available actions
        self.avail_actions = np.ones((total, n_agents, action_dim), dtype=np.float32)

        # Communication data (sent by each agent)
        self.token_ids = np.zeros((total, n_agents, max_tokens), dtype=np.int64)
        self.tokens_soft = np.zeros((total, n_agents, max_tokens, vocab_size), dtype=np.float32)
        self.latents = np.zeros((total, n_agents, latent_dim), dtype=np.float32)
        self.gates = np.zeros((total, n_agents, 1), dtype=np.float32)

        # Received messages (what each agent actually received from others)
        self.recv_token_ids = np.zeros((total, n_agents, n_others, max_tokens), dtype=np.int64)
        self.recv_latents = np.zeros((total, n_agents, n_others, latent_dim), dtype=np.float32)
        self.recv_gates = np.zeros((total, n_agents, n_others, 1), dtype=np.float32)

        # Reference embeddings for grounding loss
        self.ref_embeds = np.zeros((total, n_agents, sentence_embed_dim), dtype=np.float32)

        # Teammate history snapshots (for training with correct context)
        self.tm_actions_buf = np.zeros((total, n_agents, teammate_window), dtype=np.int64)
        self.tm_msgs_buf = np.zeros((total, n_agents, teammate_window, max_tokens), dtype=np.int64)
        self.own_obs_hist_buf = np.zeros((total, n_agents, teammate_window, obs_dim), dtype=np.float32)

        # RNN hidden states
        self.hiddens = None  # will be set dynamically

        # Computed advantages and returns
        self.advantages = np.zeros((total, n_agents), dtype=np.float32)
        self.returns = np.zeros((total, n_agents), dtype=np.float32)

        self.ptr = 0
        self.full = False

    def add(
        self,
        obs: Dict[str, np.ndarray],       # agent_id -> (n_envs, obs_dim)
        state: np.ndarray,                  # (n_envs, state_dim)
        actions: Dict[str, np.ndarray],
        rewards: Dict[str, np.ndarray],
        dones: Dict[str, np.ndarray],
        log_probs: Dict[str, np.ndarray],
        values: Dict[str, np.ndarray],
        token_ids: Dict[str, np.ndarray],
        tokens_soft: Dict[str, np.ndarray],
        latents: Dict[str, np.ndarray],
        gates: Dict[str, np.ndarray],
        avail_actions: Dict[str, np.ndarray],
        agent_ids: List[str],
        recv_token_ids: Optional[Dict[str, np.ndarray]] = None,
        recv_latents: Optional[Dict[str, np.ndarray]] = None,
        recv_gates: Optional[Dict[str, np.ndarray]] = None,
        ref_embeds: Optional[Dict[str, np.ndarray]] = None,
        tm_actions: Optional[Dict[str, np.ndarray]] = None,
        tm_msgs: Optional[Dict[str, np.ndarray]] = None,
        own_obs_hist: Optional[Dict[str, np.ndarray]] = None,
    ) -> None:
        """Add one timestep of data for all environments."""
        assert self.ptr < self.buffer_size, "Buffer overflow"

        start = self.ptr * self.n_envs
        end = start + self.n_envs

        for i, aid in enumerate(agent_ids):
            self.obs[start:end, i] = obs[aid]
            self.actions[start:end, i] = actions[aid]
            if aid in rewards:
                self.rewards[start:end, i] = rewards[aid]
            if aid in dones:
                self.dones[start:end, i] = dones[aid]
            self.log_probs[start:end, i] = log_probs[aid]
            self.values[start:end, i] = values[aid]
            self.token_ids[start:end, i] = token_ids[aid]
            self.tokens_soft[start:end, i] = tokens_soft[aid]
            self.latents[start:end, i] = latents[aid]
            self.gates[start:end, i] = gates[aid]
            self.avail_actions[start:end, i] = avail_actions[aid]

            # Store received messages (what this agent received from others)
            if recv_token_ids is not None and aid in recv_token_ids:
                self.recv_token_ids[start:end, i] = recv_token_ids[aid]
            if recv_latents is not None and aid in recv_latents:
                self.recv_latents[start:end, i] = recv_latents[aid]
            if recv_gates is not None and aid in recv_gates:
                self.recv_gates[start:end, i] = recv_gates[aid]

            # Store reference embeddings for grounding
            if ref_embeds is not None and aid in ref_embeds:
                self.ref_embeds[start:end, i] = ref_embeds[aid]

            # Store teammate history snapshots
            if tm_actions is not None and aid in tm_actions:
                self.tm_actions_buf[start:end, i] = tm_actions[aid]
            if tm_msgs is not None and aid in tm_msgs:
                self.tm_msgs_buf[start:end, i] = tm_msgs[aid]
            if own_obs_hist is not None and aid in own_obs_hist:
                self.own_obs_hist_buf[start:end, i] = own_obs_hist[aid]

        self.states[start:end] = state
        self.ptr += 1

    def compute_returns_and_advantages(
        self,
        last_values: np.ndarray,  # (n_agents,) or (n_envs, n_agents)
    ) -> None:
        """Compute GAE-lambda advantages and discounted returns."""
        total = self.ptr * self.n_envs

        if last_values.ndim == 1:
            last_values = np.tile(last_values, (self.n_envs, 1))

        for agent_idx in range(self.n_agents):
            last_gae = 0
            for t in reversed(range(self.ptr)):
                start = t * self.n_envs
                end = start + self.n_envs

                if t == self.ptr - 1:
                    next_values = last_values[:, agent_idx]
                    next_non_terminal = 1.0 - self.dones[start:end, agent_idx].astype(float)
                else:
                    next_start = (t + 1) * self.n_envs
                    next_values = self.values[next_start:next_start + self.n_envs, agent_idx]
                    next_non_terminal = 1.0 - self.dones[start:end, agent_idx].astype(float)

                delta = (
                    self.rewards[start:end, agent_idx]
                    + self.gamma * next_values * next_non_terminal
                    - self.values[start:end, agent_idx]
                )
                last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
                self.advantages[start:end, agent_idx] = last_gae

            # Returns = advantages + values
            for t in range(self.ptr):
                start = t * self.n_envs
                end = start + self.n_envs
                self.returns[start:end, agent_idx] = (
                    self.advantages[start:end, agent_idx] + self.values[start:end, agent_idx]
                )

    def get_batches(
        self,
        batch_size: int,
        agent_ids: List[str],
    ) -> Generator[Dict[str, torch.Tensor], None, None]:
        """Yield mini-batches for PPO updates.

        Each batch contains data for all agents.
        """
        total = self.ptr * self.n_envs
        indices = np.random.permutation(total)

        for start in range(0, total, batch_size):
            end = min(start + batch_size, total)
            idx = indices[start:end]

            # Normalize advantages
            adv = self.advantages[idx].copy()
            adv = (adv - adv.mean(axis=0)) / (adv.std(axis=0) + 1e-8)

            batch = {
                "obs": torch.tensor(self.obs[idx], device=self.device),
                "states": torch.tensor(self.states[idx], device=self.device),
                "actions": torch.tensor(self.actions[idx], device=self.device),
                "old_log_probs": torch.tensor(self.log_probs[idx], device=self.device),
                "old_values": torch.tensor(self.values[idx], device=self.device),
                "advantages": torch.tensor(adv, device=self.device).float(),
                "returns": torch.tensor(self.returns[idx], device=self.device).float(),
                "token_ids": torch.tensor(self.token_ids[idx], device=self.device),
                "tokens_soft": torch.tensor(self.tokens_soft[idx], device=self.device),
                "latents": torch.tensor(self.latents[idx], device=self.device),
                "gates": torch.tensor(self.gates[idx], device=self.device),
                "avail_actions": torch.tensor(self.avail_actions[idx], device=self.device),
                "dones": torch.tensor(self.dones[idx], device=self.device),
                # Received messages (correct temporal alignment)
                "recv_token_ids": torch.tensor(self.recv_token_ids[idx], device=self.device),
                "recv_latents": torch.tensor(self.recv_latents[idx], device=self.device),
                "recv_gates": torch.tensor(self.recv_gates[idx], device=self.device),
                # Reference embeddings for grounding
                "ref_embeds": torch.tensor(self.ref_embeds[idx], device=self.device),
                # Teammate history
                "tm_actions": torch.tensor(self.tm_actions_buf[idx], device=self.device),
                "tm_msgs": torch.tensor(self.tm_msgs_buf[idx], device=self.device),
                "own_obs_hist": torch.tensor(self.own_obs_hist_buf[idx], device=self.device),
            }
            yield batch

    def reset(self) -> None:
        """Reset buffer for new rollout collection."""
        self.ptr = 0
        self.full = False
