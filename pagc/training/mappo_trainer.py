"""MAPPO trainer for PAGC agents with the four-term objective."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from pagc.agents.pagc_agent import AgentOutput
from pagc.envs.vec_env import VectorizedEnv
from pagc.language.grounding import MessageToTextProjector, ReferenceGenerator
from pagc.losses.objectives import PAGCObjective
from pagc.training.buffer import MultiAgentRolloutBuffer
from pagc.utils.misc import explained_variance


class MAPPOTrainer:
    """Multi-Agent PPO trainer with PAGC communication.

    Implements CTDE training:
    - Centralized critic uses global state
    - Decentralized actors use local obs + received messages
    - Four-term objective optimizes all components jointly
    """

    def __init__(
        self,
        agent: nn.Module,
        env: VectorizedEnv,
        ref_generator: ReferenceGenerator,
        msg_projector: MessageToTextProjector,
        objective: PAGCObjective,
        config: Dict[str, Any],
        device: torch.device,
    ):
        self.agent = agent.to(device)
        self.env = env
        self.ref_generator = ref_generator
        self.msg_projector = msg_projector.to(device)
        self.objective = objective.to(device)
        self.device = device
        self.config = config

        # Training hyperparams
        self.lr = config.get("lr", 3e-4)
        self.n_epochs = config.get("n_epochs", 4)
        self.batch_size = config.get("batch_size", 256)
        self.rollout_length = config.get("rollout_length", 128)
        self.gamma = config.get("gamma", 0.99)
        self.gae_lambda = config.get("gae_lambda", 0.95)
        self.max_grad_norm = config.get("max_grad_norm", 0.5)
        self.total_timesteps = config.get("total_timesteps", 1_000_000)
        self.env_name = config.get("env_name", "mpe_spread")

        # Entropy scheduling
        self.entropy_coef_start = config.get("entropy_coef", 0.01)
        self.entropy_coef_end = config.get("entropy_coef_end", None)
        # If entropy_coef_end not specified, use constant entropy_coef
        if self.entropy_coef_end is None:
            self.entropy_coef_end = self.entropy_coef_start

        # Optimizer
        all_params = (
            list(self.agent.parameters())
            + list(self.msg_projector.parameters())
            + list(self.objective.parameters())
        )
        self.optimizer = optim.Adam(all_params, lr=self.lr, eps=1e-5)

        # Rollout buffer
        self.buffer = MultiAgentRolloutBuffer(
            buffer_size=self.rollout_length,
            n_envs=env.n_envs,
            n_agents=env.spec.n_agents,
            obs_dim=env.spec.obs_dim,
            state_dim=env.spec.state_dim,
            action_dim=env.spec.action_dim,
            max_tokens=agent.max_tokens,
            vocab_size=agent.vocab_size,
            latent_dim=agent.latent_dim,
            sentence_embed_dim=ref_generator.embed_dim,
            gamma=self.gamma,
            gae_lambda=self.gae_lambda,
            device=device,
        )

        # Teammate history buffers (per env, per agent)
        self.teammate_window = config.get("teammate_window", 10)
        self._reset_teammate_history()

        # Track hidden states
        self._hidden = {
            aid: None for aid in env.agent_ids
        }

        # Track actual episodic returns (not GAE returns)
        self._episode_returns = np.zeros(env.n_envs, dtype=np.float32)
        self._completed_episode_returns: List[float] = []

        # Step counter
        self.global_step = 0

    def _reset_teammate_history(self) -> None:
        """Reset teammate observation history."""
        self._tm_actions = {
            aid: np.zeros((self.env.n_envs, self.teammate_window), dtype=np.int64)
            for aid in self.env.agent_ids
        }
        self._tm_msgs = {
            aid: np.zeros(
                (self.env.n_envs, self.teammate_window, self.agent.max_tokens),
                dtype=np.int64,
            )
            for aid in self.env.agent_ids
        }
        self._own_obs_hist = {
            aid: np.zeros(
                (self.env.n_envs, self.teammate_window, self.env.spec.obs_dim),
                dtype=np.float32,
            )
            for aid in self.env.agent_ids
        }

    def _update_teammate_history(
        self,
        agent_id: str,
        teammate_action: np.ndarray,  # (n_envs,)
        teammate_msg: np.ndarray,     # (n_envs, max_tokens)
        own_obs: np.ndarray,          # (n_envs, obs_dim)
    ) -> None:
        """Shift history window and append new data."""
        self._tm_actions[agent_id][:, :-1] = self._tm_actions[agent_id][:, 1:]
        self._tm_actions[agent_id][:, -1] = teammate_action

        self._tm_msgs[agent_id][:, :-1] = self._tm_msgs[agent_id][:, 1:]
        self._tm_msgs[agent_id][:, -1] = teammate_msg

        self._own_obs_hist[agent_id][:, :-1] = self._own_obs_hist[agent_id][:, 1:]
        self._own_obs_hist[agent_id][:, -1] = own_obs

    def collect_rollout(self, obs: Dict[str, np.ndarray], state: np.ndarray) -> Tuple[
        Dict[str, np.ndarray], np.ndarray
    ]:
        """Collect a rollout of rollout_length steps.

        Returns the final obs and state for bootstrapping.
        """
        self.agent.eval()
        self.buffer.reset()

        # Previous step messages (for receiving)
        prev_token_ids = {
            aid: np.zeros((self.env.n_envs, self.env.spec.n_agents - 1, self.agent.max_tokens), dtype=np.int64)
            for aid in self.env.agent_ids
        }
        prev_latents = {
            aid: np.zeros((self.env.n_envs, self.env.spec.n_agents - 1, self.agent.latent_dim), dtype=np.float32)
            for aid in self.env.agent_ids
        }
        prev_gates = {
            aid: np.ones((self.env.n_envs, self.env.spec.n_agents - 1, 1), dtype=np.float32)
            for aid in self.env.agent_ids
        }

        for step in range(self.rollout_length):
            with torch.no_grad():
                step_actions = {}
                step_log_probs = {}
                step_values = {}
                step_token_ids = {}
                step_tokens_soft = {}
                step_latents = {}
                step_gates = {}
                step_outputs: Dict[str, AgentOutput] = {}

                avail = self.env.get_avail_actions()

                for i, aid in enumerate(self.env.agent_ids):
                    obs_t = torch.tensor(obs[aid], device=self.device).float()
                    state_t = torch.tensor(state, device=self.device).float()

                    # Received messages from other agents
                    recv_tok = torch.tensor(prev_token_ids[aid], device=self.device).long()
                    recv_lat = torch.tensor(prev_latents[aid], device=self.device).float()
                    recv_gate = torch.tensor(prev_gates[aid], device=self.device).float()

                    # Teammate history
                    tm_act = torch.tensor(self._tm_actions[aid], device=self.device).long()
                    tm_msg = torch.tensor(self._tm_msgs[aid], device=self.device).long()
                    own_hist = torch.tensor(self._own_obs_hist[aid], device=self.device).float()

                    avail_t = torch.tensor(avail[aid], device=self.device).float()

                    output = self.agent(
                        obs=obs_t,
                        received_token_ids=recv_tok,
                        received_latent=recv_lat,
                        received_gate=recv_gate,
                        teammate_actions=tm_act,
                        teammate_msgs=tm_msg,
                        own_obs_history=own_hist,
                        hidden=self._hidden[aid],
                        avail_actions=avail_t,
                        deterministic=False,
                        state=state_t,
                    )

                    value = self.agent.get_value(state_t)

                    self._hidden[aid] = output.hidden

                    step_actions[aid] = output.action.cpu().numpy()
                    step_log_probs[aid] = output.action_log_prob.cpu().numpy()
                    step_values[aid] = value.squeeze(-1).cpu().numpy()
                    step_token_ids[aid] = output.token_ids.cpu().numpy()
                    step_tokens_soft[aid] = output.tokens.cpu().numpy()
                    step_latents[aid] = output.latent.cpu().numpy()
                    step_gates[aid] = output.gate.cpu().numpy()
                    step_outputs[aid] = output

                # Prepare received messages for next step
                for i, aid in enumerate(self.env.agent_ids):
                    others = [a for a in self.env.agent_ids if a != aid]
                    for j, oid in enumerate(others):
                        prev_token_ids[aid][:, j] = step_token_ids[oid]
                        prev_latents[aid][:, j] = step_latents[oid]
                        prev_gates[aid][:, j] = step_gates[oid]

                    # Update teammate history
                    if len(others) > 0:
                        # Use first other agent's data (simplified for 2-agent case)
                        oid = others[0]
                        self._update_teammate_history(
                            aid,
                            step_actions[oid],
                            step_token_ids[oid],
                            obs[aid],
                        )

            # Store in buffer (with received messages, ref embeddings, teammate history)
            # Compute reference embeddings from current state summaries
            summaries = self.env.get_state_summaries()
            step_ref_embeds = {}
            for aid in self.env.agent_ids:
                texts = summaries[aid]  # list of n_envs strings
                embeds = self.ref_generator.encode_texts(texts)  # (n_envs, embed_dim)
                step_ref_embeds[aid] = embeds.cpu().numpy()

            # Snapshot received messages (what each agent received this step)
            step_recv_token_ids = {aid: prev_token_ids[aid].copy() for aid in self.env.agent_ids}
            step_recv_latents = {aid: prev_latents[aid].copy() for aid in self.env.agent_ids}
            step_recv_gates = {aid: prev_gates[aid].copy() for aid in self.env.agent_ids}

            # Snapshot teammate history
            step_tm_actions = {aid: self._tm_actions[aid].copy() for aid in self.env.agent_ids}
            step_tm_msgs = {aid: self._tm_msgs[aid].copy() for aid in self.env.agent_ids}
            step_own_obs_hist = {aid: self._own_obs_hist[aid].copy() for aid in self.env.agent_ids}

            self.buffer.add(
                obs=obs,
                state=state,
                actions=step_actions,
                rewards={},  # will be filled after env step
                dones={},
                log_probs=step_log_probs,
                values=step_values,
                token_ids=step_token_ids,
                tokens_soft=step_tokens_soft,
                latents=step_latents,
                gates=step_gates,
                avail_actions=avail,
                agent_ids=self.env.agent_ids,
                recv_token_ids=step_recv_token_ids,
                recv_latents=step_recv_latents,
                recv_gates=step_recv_gates,
                ref_embeds=step_ref_embeds,
                tm_actions=step_tm_actions,
                tm_msgs=step_tm_msgs,
                own_obs_hist=step_own_obs_hist,
            )

            # Environment step
            action_arrays = {
                aid: step_actions[aid] for aid in self.env.agent_ids
            }
            obs, state, rewards, dones, truncs, infos = self.env.step(action_arrays)

            # Fill in rewards and dones for the step we just stored
            idx_start = (self.buffer.ptr - 1) * self.env.n_envs
            idx_end = idx_start + self.env.n_envs
            for i, aid in enumerate(self.env.agent_ids):
                self.buffer.rewards[idx_start:idx_end, i] = rewards[aid]
                self.buffer.dones[idx_start:idx_end, i] = dones[aid] | truncs[aid]

            # Track actual episodic returns
            # Sum rewards across agents for team return
            step_team_reward = sum(rewards[aid] for aid in self.env.agent_ids)
            self._episode_returns += step_team_reward

            # Record completed episodes
            any_done = np.zeros(self.env.n_envs, dtype=bool)
            for aid in self.env.agent_ids:
                any_done |= dones[aid] | truncs[aid]
            for e in range(self.env.n_envs):
                if any_done[e]:
                    self._completed_episode_returns.append(float(self._episode_returns[e]))
                    self._episode_returns[e] = 0.0

            self.global_step += self.env.n_envs

            # Reset hidden states for done environments
            for i, aid in enumerate(self.env.agent_ids):
                done_mask = dones[aid] | truncs[aid]
                if done_mask.any() and self._hidden[aid] is not None:
                    if isinstance(self._hidden[aid], tuple):
                        for h in self._hidden[aid]:
                            h[:, done_mask] = 0
                    else:
                        self._hidden[aid][:, done_mask] = 0

        # Compute last values for bootstrapping
        with torch.no_grad():
            state_t = torch.tensor(state, device=self.device).float()
            last_values = self.agent.get_value(state_t).squeeze(-1).cpu().numpy()
            # Replicate for all agents
            last_values_all = np.stack([last_values] * self.env.spec.n_agents, axis=-1)
            if last_values_all.ndim == 1:
                last_values_all = last_values_all.reshape(self.env.n_envs, -1)

        self.buffer.compute_returns_and_advantages(last_values_all)
        return obs, state

    def update(self) -> Dict[str, float]:
        """Perform PPO update with the four-term objective.

        Returns dict of loss metrics.
        """
        self.agent.train()
        all_metrics = {}
        n_updates = 0

        # Update entropy coefficient based on schedule
        progress = min(self.global_step / max(self.total_timesteps, 1), 1.0)
        current_entropy_coef = (
            self.entropy_coef_start
            + (self.entropy_coef_end - self.entropy_coef_start) * progress
        )
        self.objective.ppo_loss.set_entropy_coef(current_entropy_coef)

        for epoch in range(self.n_epochs):
            for batch in self.buffer.get_batches(self.batch_size, self.env.agent_ids):
                epoch_metrics = self._update_step(batch)
                for k, v in epoch_metrics.items():
                    all_metrics[k] = all_metrics.get(k, 0) + v
                n_updates += 1

        # Average metrics
        if n_updates > 0:
            all_metrics = {k: v / n_updates for k, v in all_metrics.items()}

        # Track entropy coefficient
        all_metrics["entropy_coef"] = current_entropy_coef

        # Anneal Gumbel temperature
        if hasattr(self.agent, "message_head") and hasattr(self.agent.message_head, "tokenizer"):
            temp = self.agent.message_head.tokenizer.anneal_temperature()
            all_metrics["gumbel_temp"] = temp

        return all_metrics

    def _update_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        """Single update step on a mini-batch."""
        total_loss = torch.tensor(0.0, device=self.device)
        all_info = {}

        # Process each agent
        for agent_idx in range(self.env.spec.n_agents):
            obs_i = batch["obs"][:, agent_idx]          # (B, obs_dim)
            actions_i = batch["actions"][:, agent_idx]   # (B,)
            old_lp_i = batch["old_log_probs"][:, agent_idx]
            old_v_i = batch["old_values"][:, agent_idx]
            adv_i = batch["advantages"][:, agent_idx]
            ret_i = batch["returns"][:, agent_idx]
            tokens_i = batch["tokens_soft"][:, agent_idx]  # (B, max_tok, vocab)
            gate_i = batch["gates"][:, agent_idx]           # (B, 1)
            avail_i = batch["avail_actions"][:, agent_idx]

            # FIX BUG 3: Use stored received messages (temporally correct)
            recv_tok = batch["recv_token_ids"][:, agent_idx]   # (B, n_others, max_tok)
            recv_lat = batch["recv_latents"][:, agent_idx]     # (B, n_others, latent_dim)
            recv_gate = batch["recv_gates"][:, agent_idx]      # (B, n_others, 1)

            # FIX BUG 4: Use stored teammate history (not zeros)
            tm_act = batch["tm_actions"][:, agent_idx]       # (B, window)
            tm_msg = batch["tm_msgs"][:, agent_idx]          # (B, window, max_tok)
            own_hist = batch["own_obs_hist"][:, agent_idx]   # (B, window, obs_dim)

            # Forward pass through agent
            # FIX BUG 5: Unpack 6 values (including fresh latent)
            log_probs, entropy, new_tokens, new_gate, _, new_latent = self.agent.evaluate_actions(
                obs=obs_i,
                received_token_ids=recv_tok,
                received_latent=recv_lat,
                received_gate=recv_gate,
                teammate_actions=tm_act,
                teammate_msgs=tm_msg,
                own_obs_history=own_hist,
                hidden=None,
                avail_actions=avail_i,
                actions=actions_i,
                state=batch["states"],
            )

            # Value
            values = self.agent.get_value(batch["states"]).squeeze(-1)

            # --- Language Grounding ---
            # FIX BUG 5: Use fresh latent from evaluate_actions (not stale buffer)
            msg_embed = self.msg_projector(new_tokens, new_latent)

            # FIX BUG 1: Use real reference embeddings (not random noise)
            ref_embed = batch["ref_embeds"][:, agent_idx]  # (B, sentence_embed_dim)

            # --- Counterfactual Utility ---
            # FIX BUG 2 + 7: Policy-based utility using masked forward pass
            # Masked forward (zero out received messages)
            zero_tok = torch.zeros_like(recv_tok)
            zero_lat = torch.zeros_like(recv_lat)
            zero_gate = torch.zeros_like(recv_gate)

            log_probs_masked, _, _, _, _, _ = self.agent.evaluate_actions(
                obs=obs_i,
                received_token_ids=zero_tok,
                received_latent=zero_lat,
                received_gate=zero_gate,
                teammate_actions=tm_act,
                teammate_msgs=tm_msg,
                own_obs_history=own_hist,
                hidden=None,
                avail_actions=avail_i,
                actions=actions_i,
                state=batch["states"],
            )

            # Policy-based utility: log π(a|s,m) - log π(a|s,∅)
            # Positive = messages increase probability of selected action
            # Use as q_with/q_without for the utility loss
            q_with = log_probs.detach()
            q_without = log_probs_masked.detach()

            # --- Full Objective ---
            loss, info = self.objective(
                log_probs=log_probs,
                old_log_probs=old_lp_i,
                advantages=adv_i,
                values=values,
                old_values=old_v_i,
                returns=ret_i,
                entropy=entropy,
                msg_embedding=msg_embed,
                ref_embedding=ref_embed,
                agent_tokens=new_tokens,
                ref_token_ids=None,
                q_with_msg=q_with,
                q_without_msg=q_without,
                gate=new_gate,
                token_dist=new_tokens,
            )

            total_loss = total_loss + loss
            for k, v in info.items():
                all_info[k] = all_info.get(k, 0) + v

        # Average over agents
        total_loss = total_loss / self.env.spec.n_agents
        for k in all_info:
            all_info[k] /= self.env.spec.n_agents

        # Optimize
        self.optimizer.zero_grad()
        total_loss.backward()
        nn.utils.clip_grad_norm_(
            list(self.agent.parameters()) + list(self.msg_projector.parameters()),
            self.max_grad_norm,
        )
        self.optimizer.step()

        return all_info

    def train(self, logger=None, wandb_run=None) -> Dict[str, Any]:
        """Main training loop."""
        obs, state = self.env.reset(seed=self.config.get("seed", 0))
        self._reset_teammate_history()
        self._hidden = {aid: None for aid in self.env.agent_ids}

        results = {"steps": [], "metrics": []}
        best_return = -float("inf")
        log_interval = self.config.get("log_interval", 10)
        save_interval = self.config.get("save_interval", 50)
        output_dir = self.config.get("output_dir", "outputs/pagc")

        iteration = 0
        while self.global_step < self.total_timesteps:
            # Collect rollout
            obs, state = self.collect_rollout(obs, state)

            # Update
            metrics = self.update()

            iteration += 1

            # Logging
            if iteration % log_interval == 0:
                # Use actual episodic returns (not GAE returns)
                if self._completed_episode_returns:
                    mean_return = np.mean(self._completed_episode_returns[-100:])
                else:
                    mean_return = 0.0
                metrics["mean_return"] = mean_return
                metrics["n_episodes"] = len(self._completed_episode_returns)
                metrics["global_step"] = self.global_step

                if logger:
                    logger.info(
                        f"Step {self.global_step}: "
                        f"return={mean_return:.3f}, "
                        f"loss={metrics.get('total_loss', 0):.4f}, "
                        f"entropy={metrics.get('rl/entropy', 0):.4f}, "
                        f"ent_coef={metrics.get('entropy_coef', 0):.4f}, "
                        f"comm_rate={metrics.get('budget/comm_rate', 0):.3f}"
                    )

                if wandb_run:
                    wandb_run.log(metrics, step=self.global_step)

                results["steps"].append(self.global_step)
                results["metrics"].append(metrics)

            # Save checkpoint
            if iteration % save_interval == 0:
                from pagc.utils.logging import save_checkpoint
                if self._completed_episode_returns:
                    current_return = np.mean(self._completed_episode_returns[-100:])
                else:
                    current_return = -float("inf")
                is_best = current_return > best_return
                if is_best:
                    best_return = current_return
                save_checkpoint(
                    {
                        "agent": self.agent.state_dict(),
                        "msg_projector": self.msg_projector.state_dict(),
                        "objective": self.objective.state_dict(),
                        "optimizer": self.optimizer.state_dict(),
                        "global_step": self.global_step,
                        "config": self.config,
                    },
                    filepath=f"{output_dir}/checkpoint_{self.global_step}.pt",
                    is_best=is_best,
                )

        return results
