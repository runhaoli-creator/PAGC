"""Main training entrypoint for PAGC.

Usage:
    python -m pagc.training.train env_name=mpe_spread seed=0
    python -m pagc.training.train env_name=overcooked seed=42 total_timesteps=2000000
    python -m pagc.training.train env_name=lbf seed=0 gpu_id=1
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Dict

import torch

from pagc.agents.pagc_agent import PAGCAgent
from pagc.agents.init_utils import init_agent
from pagc.envs.vec_env import VectorizedEnv
from pagc.language.grounding import MessageToTextProjector, ReferenceGenerator, get_sentence_embed_dim
from pagc.losses.objectives import PAGCObjective
from pagc.training.mappo_trainer import MAPPOTrainer
from pagc.utils.misc import set_seed, get_device, count_parameters
from pagc.utils.logging import setup_logger, MetricsTracker


def build_from_config(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Build all components from a flat config dict."""
    device = get_device(cfg.get("gpu_id"))
    set_seed(cfg.get("seed", 0))

    env_name = cfg.get("env_name", "mpe_spread")
    n_envs = cfg.get("n_envs", 8)

    # Environment kwargs with sensible defaults per env
    env_kwargs = dict(cfg.get("env_kwargs", {}))
    if env_name == "lbf":
        env_kwargs.setdefault("grid_size", cfg.get("lbf_grid_size", 8))
        env_kwargs.setdefault("n_agents", cfg.get("lbf_n_agents", 2))
        env_kwargs.setdefault("n_food", cfg.get("lbf_n_food", 2))
        env_kwargs.setdefault("max_level", cfg.get("lbf_max_level", 2))
        env_kwargs.setdefault("max_steps", cfg.get("lbf_max_steps", 50))
        env_kwargs.setdefault("sight", cfg.get("lbf_sight", 8))
        env_kwargs.setdefault("force_coop", cfg.get("lbf_force_coop", True))
        env_kwargs.setdefault("reward_shaping", cfg.get("reward_shaping", True))
        env_kwargs.setdefault("shaping_coef", cfg.get("shaping_coef", 0.1))
    elif env_name == "overcooked":
        env_kwargs.setdefault("layout_name", cfg.get("oc_layout", "cramped_room"))
        env_kwargs.setdefault("max_steps", cfg.get("oc_max_steps", 400))
        env_kwargs.setdefault("reward_shaping", cfg.get("reward_shaping", True))
        env_kwargs.setdefault("shaping_coef", cfg.get("shaping_coef", 1.0))

    env = VectorizedEnv(env_name, n_envs=n_envs, **env_kwargs)

    # Build PAGC agent
    agent = PAGCAgent(
        obs_dim=env.spec.obs_dim,
        action_dim=env.spec.action_dim,
        state_dim=env.spec.state_dim,
        n_agents=env.spec.n_agents,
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

    # Apply orthogonal initialization
    init_agent(agent)

    # Language grounding
    ref_generator = ReferenceGenerator(
        model_name=cfg.get("sentence_model", "all-MiniLM-L6-v2"),
        device=str(device),
    )
    _sent_model = cfg.get("sentence_model", "all-MiniLM-L6-v2")
    msg_projector = MessageToTextProjector(
        vocab_size=cfg.get("vocab_size", 64),
        max_tokens=cfg.get("max_tokens", 8),
        latent_dim=cfg.get("latent_dim", 32),
        sentence_embed_dim=get_sentence_embed_dim(_sent_model),
    )

    # Four-term objective
    objective = PAGCObjective(
        alpha=cfg.get("alpha", 1.0),
        beta=cfg.get("beta", 0.5),
        gamma=cfg.get("gamma_budget", 0.1),
        clip_eps=cfg.get("clip_eps", 0.2),
        value_loss_coef=cfg.get("value_loss_coef", 0.5),
        entropy_coef=cfg.get("entropy_coef", 0.01),
        vocab_size=cfg.get("vocab_size", 64),
        target_comm_rate=cfg.get("target_comm_rate", 0.5),
    )

    return {
        "agent": agent,
        "env": env,
        "ref_generator": ref_generator,
        "msg_projector": msg_projector,
        "objective": objective,
        "device": device,
        "config": cfg,
    }


def train(components: Dict[str, Any]) -> Dict[str, Any]:
    """Train PAGC with MAPPO."""
    trainer = MAPPOTrainer(
        agent=components["agent"],
        env=components["env"],
        ref_generator=components["ref_generator"],
        msg_projector=components["msg_projector"],
        objective=components["objective"],
        config=components["config"],
        device=components["device"],
    )

    output_dir = components["config"].get("output_dir", "outputs/pagc")
    logger = setup_logger("pagc_train", output_dir)
    logger.info(f"Agent parameters: {count_parameters(components['agent']):,}")
    logger.info(f"Config: {components['config']}")

    try:
        import wandb
        use_wandb = components["config"].get("use_wandb", False)
        if use_wandb:
            run = wandb.init(
                project="pagc",
                config=components["config"],
                name=f"{components['config']['env_name']}_pagc_s{components['config'].get('seed', 0)}",
            )
        else:
            run = None
    except ImportError:
        run = None

    results = trainer.train(logger=logger, wandb_run=run)

    if run:
        run.finish()

    return results


def main() -> None:
    """Main entry point. Accepts simple key=value args from CLI."""
    cfg = {
        "env_name": "mpe_spread",
        "seed": 0,
        "n_envs": 8,
        "total_timesteps": 1_000_000,
        "lr": 3e-4,
        "rollout_length": 128,
        "n_epochs": 4,
        "batch_size": 256,
        "gamma": 0.99,
        "gae_lambda": 0.95,
        "max_grad_norm": 0.5,
        "hidden_dim": 128,
        "obs_embed_dim": 128,
        "msg_embed_dim": 64,
        "teammate_embed_dim": 32,
        "vocab_size": 64,
        "max_tokens": 8,
        "latent_dim": 32,
        "teammate_window": 10,
        "alpha": 1.0,
        "beta": 0.5,
        "gamma_budget": 0.1,
        "clip_eps": 0.2,
        "value_loss_coef": 0.5,
        "entropy_coef": 0.05,
        "entropy_coef_end": 0.02,
        "target_comm_rate": 0.5,
        "share_params": True,
        "rnn_type": "feedforward",
        "sentence_model": "all-MiniLM-L6-v2",
        "use_wandb": False,
        "output_dir": "outputs/pagc",
        "log_interval": 10,
        "save_interval": 50,
        "gpu_id": 0,
    }

    # Override from CLI args
    # Supports both key=value and --key value styles:
    #   python -m pagc.training.train env_name=lbf seed=42
    #   python -m pagc.training.train --env_name lbf --seed 42
    args = sys.argv[1:]
    i = 0
    while i < len(args):
        arg = args[i]
        if "=" in arg:
            key, value = arg.lstrip("-").split("=", 1)
        elif arg.startswith("--") and i + 1 < len(args):
            key = arg.lstrip("-")
            i += 1
            value = args[i]
        else:
            i += 1
            continue
        if isinstance(value, str):
            if value.lower() in ("true", "false"):
                value = value.lower() == "true"
            else:
                try:
                    value = int(value)
                except ValueError:
                    try:
                        value = float(value)
                    except ValueError:
                        pass
        cfg[key] = value
        i += 1

    if cfg.get("output_dir") == "outputs/pagc":
        cfg["output_dir"] = f"outputs/{cfg['env_name']}_pagc_s{cfg['seed']}"
    os.makedirs(cfg["output_dir"], exist_ok=True)

    components = build_from_config(cfg)
    results = train(components)
    print(f"Training complete. Results saved to {cfg['output_dir']}")


if __name__ == "__main__":
    main()
