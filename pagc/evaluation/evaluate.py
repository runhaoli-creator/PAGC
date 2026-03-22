"""Evaluation module for PAGC agents.

Usage:
    python -m pagc.evaluation.evaluate --checkpoint outputs/pagc/checkpoint_best.pt
    python -m pagc.evaluation.evaluate --checkpoint outputs/pagc/checkpoint_best.pt --env overcooked --n_episodes 50
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from pagc.agents.pagc_agent import PAGCAgent
from pagc.envs.vec_env import VectorizedEnv, make_env
from pagc.language.grounding import ReferenceGenerator, MessageToTextProjector, get_sentence_embed_dim
from pagc.utils.misc import get_device


class PAGCEvaluator:
    """Evaluation suite for PAGC.

    Metrics:
    1. Performance: episodic return, success rate
    2. Communication ablation: return drop when messages masked
    3. Robustness: message dropout at various rates
    4. Interpretability: embedding cosine similarity, comm rate
    """

    def __init__(
        self,
        agent: PAGCAgent,
        env_name: str,
        ref_generator: ReferenceGenerator,
        msg_projector: MessageToTextProjector,
        device: torch.device,
        env_kwargs: Optional[Dict] = None,
    ):
        self.agent = agent.to(device)
        self.env_name = env_name
        self.ref_generator = ref_generator
        self.msg_projector = msg_projector.to(device)
        self.device = device
        self.env_kwargs = env_kwargs or {}

    @torch.no_grad()
    def evaluate_performance(
        self,
        n_episodes: int = 100,
        seed: int = 0,
        deterministic: bool = False,
    ) -> Dict[str, float]:
        """Evaluate episodic return and success rate."""
        self.agent.eval()
        env = make_env(self.env_name, **self.env_kwargs)
        returns = []
        successes = []
        tw = self.agent.teammate_encoder.window_size

        for ep in range(n_episodes):
            obs, state = env.reset(seed=seed + ep)
            episode_return = 0.0
            done = False
            step = 0
            hidden = {aid: None for aid in env.agent_ids}

            prev_token_ids = {
                aid: np.zeros((1, max(env.spec.n_agents - 1, 1), self.agent.max_tokens), dtype=np.int64)
                for aid in env.agent_ids
            }
            prev_latents = {
                aid: np.zeros((1, max(env.spec.n_agents - 1, 1), self.agent.latent_dim), dtype=np.float32)
                for aid in env.agent_ids
            }
            prev_gates = {
                aid: np.ones((1, max(env.spec.n_agents - 1, 1), 1), dtype=np.float32)
                for aid in env.agent_ids
            }
            tm_actions_buf = {aid: np.zeros((1, tw), dtype=np.int64) for aid in env.agent_ids}
            tm_msgs_buf = {aid: np.zeros((1, tw, self.agent.max_tokens), dtype=np.int64) for aid in env.agent_ids}
            own_obs_buf = {aid: np.zeros((1, tw, env.spec.obs_dim), dtype=np.float32) for aid in env.agent_ids}

            while not done and step < env.spec.max_steps:
                actions = {}
                step_data = {}
                for aid in env.agent_ids:
                    obs_t = torch.tensor(obs[aid], device=self.device).float().unsqueeze(0)
                    state_t = torch.tensor(state, device=self.device).float().reshape(1, -1)
                    recv_tok = torch.tensor(prev_token_ids[aid], device=self.device).long()
                    recv_lat = torch.tensor(prev_latents[aid], device=self.device).float()
                    recv_gate = torch.tensor(prev_gates[aid], device=self.device).float()
                    tm_act = torch.tensor(tm_actions_buf[aid], device=self.device).long()
                    tm_msg = torch.tensor(tm_msgs_buf[aid], device=self.device).long()
                    own_hist = torch.tensor(own_obs_buf[aid], device=self.device).float()

                    output = self.agent(
                        obs=obs_t,
                        received_token_ids=recv_tok,
                        received_latent=recv_lat,
                        received_gate=recv_gate,
                        teammate_actions=tm_act,
                        teammate_msgs=tm_msg,
                        own_obs_history=own_hist,
                        hidden=hidden.get(aid),
                        deterministic=deterministic,
                        state=state_t,
                    )
                    actions[aid] = output.action.item()
                    hidden[aid] = output.hidden
                    step_data[aid] = {
                        "token_ids": output.token_ids.cpu().numpy(),
                        "latent": output.latent.cpu().numpy(),
                        "gate": output.gate.cpu().numpy(),
                    }

                for aid in env.agent_ids:
                    others = [a for a in env.agent_ids if a != aid]
                    for j, oid in enumerate(others):
                        prev_token_ids[aid][0, j] = step_data[oid]["token_ids"]
                        prev_latents[aid][0, j] = step_data[oid]["latent"]
                        prev_gates[aid][0, j] = step_data[oid]["gate"]
                    if others:
                        oid = others[0]
                        tm_actions_buf[aid][0, :-1] = tm_actions_buf[aid][0, 1:]
                        tm_actions_buf[aid][0, -1] = actions[oid]
                        tm_msgs_buf[aid][0, :-1] = tm_msgs_buf[aid][0, 1:]
                        tm_msgs_buf[aid][0, -1] = step_data[oid]["token_ids"]
                        own_obs_buf[aid][0, :-1] = own_obs_buf[aid][0, 1:]
                        own_obs_buf[aid][0, -1] = obs[aid]

                result = env.step(actions)
                episode_return += sum(result.rewards.values())
                done = all(result.dones.values()) or all(result.truncations.values())
                obs = result.obs
                state = result.state
                step += 1

            returns.append(episode_return)
            successes.append(1.0 if episode_return > 0 else 0.0)

        env.close()
        return {
            "mean_return": float(np.mean(returns)),
            "std_return": float(np.std(returns)),
            "median_return": float(np.median(returns)),
            "success_rate": float(np.mean(successes)),
            "min_return": float(np.min(returns)),
            "max_return": float(np.max(returns)),
        }

    def run_full_evaluation(
        self,
        n_episodes: int = 100,
        seed: int = 0,
        output_path: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run the complete evaluation suite."""
        results = {}

        print("Evaluating performance...")
        results["performance"] = self.evaluate_performance(n_episodes, seed)

        if output_path:
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            with open(output_path, "w") as f:
                json.dump(results, f, indent=2, default=str)
            print(f"Results saved to {output_path}")

        return results


def _extract_env_kwargs(cfg: Dict[str, Any], env_name: str) -> Dict[str, Any]:
    env_kwargs = dict(cfg.get("env_kwargs", {}))
    if env_name == "mpe_spread":
        for key in ["n_agents", "max_steps", "obs_radius", "continuous_actions"]:
            if key in cfg and key not in env_kwargs:
                env_kwargs[key] = cfg[key]
    elif env_name == "lbf":
        for key in ["n_agents", "n_food", "grid_size", "max_level", "max_steps", "sight", "force_coop"]:
            if key in cfg and key not in env_kwargs:
                env_kwargs[key] = cfg[key]
    elif env_name == "overcooked":
        for key in ["layout_name", "max_steps"]:
            if key in cfg and key not in env_kwargs:
                env_kwargs[key] = cfg[key]
    return env_kwargs


def _resolve_checkpoint(checkpoint_arg: str) -> str:
    matches = sorted(glob.glob(checkpoint_arg))
    if matches:
        return matches[-1]
    if Path(checkpoint_arg).exists():
        return checkpoint_arg
    raise FileNotFoundError(f"Checkpoint not found: {checkpoint_arg}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a trained PAGC agent")
    parser.add_argument("--checkpoint", type=str, required=True, help="Checkpoint path or glob")
    parser.add_argument("--env", type=str, default=None, help="Override env name")
    parser.add_argument("--output", type=str, default=None, help="Output eval json path")
    parser.add_argument("--n_episodes", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--gpu_id", type=int, default=0)
    args = parser.parse_args()

    ckpt_path = _resolve_checkpoint(args.checkpoint)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = dict(checkpoint.get("config", {}))
    if args.env is not None:
        cfg["env_name"] = args.env

    env_name = cfg.get("env_name", "mpe_spread")
    env_kwargs = _extract_env_kwargs(cfg, env_name)

    probe_env = make_env(env_name, **env_kwargs)
    env_spec = probe_env.spec
    probe_env.close()

    agent = PAGCAgent(
        obs_dim=env_spec.obs_dim,
        action_dim=env_spec.action_dim,
        state_dim=env_spec.state_dim,
        n_agents=env_spec.n_agents,
        obs_embed_dim=cfg.get("obs_embed_dim", 128),
        msg_embed_dim=cfg.get("msg_embed_dim", 64),
        teammate_embed_dim=cfg.get("teammate_embed_dim", 32),
        hidden_dim=cfg.get("hidden_dim", 128),
        rnn_type=cfg.get("rnn_type", "feedforward"),
        vocab_size=cfg.get("vocab_size", 64),
        max_tokens=cfg.get("max_tokens", 8),
        latent_dim=cfg.get("latent_dim", 32),
        teammate_window=cfg.get("teammate_window", 10),
        share_params=cfg.get("share_params", True),
    )
    missing, unexpected = agent.load_state_dict(checkpoint.get("agent", {}), strict=False)
    if missing:
        print(f"[eval] missing agent keys: {len(missing)}")
    if unexpected:
        print(f"[eval] unexpected agent keys: {len(unexpected)}")

    device = get_device(args.gpu_id)
    ref_generator = ReferenceGenerator(
        model_name=cfg.get("sentence_model", "all-MiniLM-L6-v2"),
        device=str(device),
    )
    _sent_model = cfg.get("sentence_model", "all-MiniLM-L6-v2")
    _embed_dim = get_sentence_embed_dim(_sent_model)
    if "msg_projector" in checkpoint:
        for k, v in checkpoint["msg_projector"].items():
            if k == "combine.0.bias":
                _embed_dim = v.shape[0]
                break
    msg_projector = MessageToTextProjector(
        vocab_size=cfg.get("vocab_size", 64),
        max_tokens=cfg.get("max_tokens", 8),
        latent_dim=cfg.get("latent_dim", 32),
        sentence_embed_dim=_embed_dim,
    )
    if "msg_projector" in checkpoint:
        msg_projector.load_state_dict(checkpoint["msg_projector"], strict=False)

    evaluator = PAGCEvaluator(
        agent=agent,
        env_name=env_name,
        ref_generator=ref_generator,
        msg_projector=msg_projector,
        device=device,
        env_kwargs=env_kwargs,
    )

    output_path = args.output
    if output_path is None:
        output_path = str(Path(ckpt_path).with_name("eval_results.json"))

    results = evaluator.run_full_evaluation(
        n_episodes=args.n_episodes,
        seed=args.seed,
        output_path=output_path,
    )
    print(json.dumps(results.get("performance", {}), indent=2, default=str))


if __name__ == "__main__":
    main()
