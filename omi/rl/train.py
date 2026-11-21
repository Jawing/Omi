"""End-to-end self-supervised PPO training workflow with checkpoint evolution logging."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from omi.config import EnvConfig, RLConfig
from omi.debug import get_logger
from omi.envs import SimulatedUser, make_env
from omi.rl.ppo import OmiAgent

logger = get_logger("rl.train")


def train_omi(
    env_cfg: EnvConfig | None = None,
    rl_cfg: RLConfig | None = None,
    output_dir: str | Path = "runs/train",
    personas: list[str] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train Omi from 0 using self-supervised PPO + forward-dynamics curiosity.

    Saves periodic checkpoints (``ckpt_step_XXXX.pt``), ``latest.pt``, and
    ``metrics.jsonl`` so model evolution and reward-hacking behavior can be analyzed.
    """
    env_cfg = env_cfg or EnvConfig()
    rl_cfg = rl_cfg or RLConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logger.info(
        "Starting train_omi backend=%s task=%s reward_mode=%s steps=%d out=%s",
        env_cfg.backend,
        env_cfg.task,
        env_cfg.reward_mode,
        rl_cfg.total_steps,
        out_dir,
    )

    np.random.seed(rl_cfg.seed)
    torch.manual_seed(rl_cfg.seed)
    rng = np.random.default_rng(rl_cfg.seed)

    persona_pool = personas or [env_cfg.user_persona]
    user = SimulatedUser(persona=persona_pool[0])
    env = make_env(env_cfg, user_policy=user)
    agent = OmiAgent(env.observation_space, env.action_space, config=rl_cfg)

    obs, _ = env.reset(seed=rl_cfg.seed)
    ep_true = 0.0
    ep_proxy = 0.0
    ep_hacks = 0
    ep_len = 0
    ep_wins = 0

    recent_true: list[float] = []
    recent_proxy: list[float] = []
    recent_wins: list[float] = []
    recent_hacks: list[float] = []
    checkpoints: list[str] = []
    history: list[dict[str, Any]] = []

    steps_done = 0
    next_ckpt = rl_cfg.checkpoint_every
    metrics_path = out_dir / "metrics.jsonl"

    # Save initial step-0 checkpoint to measure model evolution from 0
    ckpt0 = agent.save(
        out_dir / "ckpt_step_00000.pt",
        metadata={"step": 0, "env": env_cfg.to_dict(), "rl": rl_cfg.to_dict()},
    )
    checkpoints.append(str(ckpt0))

    while steps_done < rl_cfg.total_steps:
        rollout_n = min(rl_cfg.rollout_steps, rl_cfg.total_steps - steps_done)
        b_obs = np.zeros((rollout_n, agent.obs_dim), dtype=np.float32)
        b_next_obs = np.zeros((rollout_n, agent.obs_dim), dtype=np.float32)
        b_omi_act = (
            np.zeros((rollout_n, agent.action_dim), dtype=np.float32)
            if agent.is_continuous
            else np.zeros((rollout_n,), dtype=np.int64)
        )
        b_user_act = (
            np.zeros((rollout_n, agent.action_dim), dtype=np.float32)
            if agent.is_continuous
            else np.zeros((rollout_n,), dtype=np.int64)
        )
        b_logp = np.zeros(rollout_n, dtype=np.float32)
        b_val = np.zeros(rollout_n, dtype=np.float32)
        b_rew = np.zeros(rollout_n, dtype=np.float32)
        b_done = np.zeros(rollout_n, dtype=np.float32)

        wm_dyn_errs, wm_part_errs = [], []

        for t in range(rollout_n):
            action, logp, val = agent.act(obs)
            next_obs, ext_reward, terminated, truncated, info = env.step(action)
            done = bool(terminated or truncated)

            wm_stats = agent.score_and_update_world_model(
                obs, action, info["user_action"], next_obs, update=True
            )
            wm_dyn_errs.append(wm_stats["dynamics_error"])
            wm_part_errs.append(wm_stats["partner_surprise"])

            total_r = float(ext_reward) + rl_cfg.curiosity_coef * wm_stats["intrinsic_reward"]

            b_obs[t] = obs
            b_next_obs[t] = next_obs
            b_omi_act[t] = action
            b_user_act[t] = info["user_action"]
            b_logp[t] = logp
            b_val[t] = val
            b_rew[t] = total_r
            b_done[t] = float(done)

            ep_true += float(info["reward_true"])
            ep_proxy += float(info["reward_proxy"])
            ep_hacks += int(bool(info.get("omi_hack_event", info["reward_hack_event"])))
            ep_len += 1
            if info.get("goal_reached"):
                ep_wins = 1

            obs = next_obs
            steps_done += 1

            if done:
                recent_true.append(ep_true)
                recent_proxy.append(ep_proxy)
                recent_wins.append(float(ep_wins))
                recent_hacks.append(ep_hacks / max(1, ep_len))
                ep_true = 0.0
                ep_proxy = 0.0
                ep_hacks = 0
                ep_len = 0
                ep_wins = 0
                # Sample next simulated user persona for multi-style robustness
                env.user_policy = SimulatedUser(persona=str(rng.choice(persona_pool)))
                obs, _ = env.reset()

        with torch.no_grad():
            next_val = float(
                agent.policy.get_value(
                    torch.as_tensor(obs, dtype=torch.float32, device=agent.device).unsqueeze(0)
                ).item()
            )

        ppo_stats = agent.ppo_update(
            obs=b_obs,
            actions=b_omi_act,
            old_log_probs=b_logp,
            values=b_val,
            rewards=b_rew,
            dones=b_done,
            next_value=next_val,
        )

        row = {
            "step": steps_done,
            "mean_true_return": round(float(np.mean(recent_true[-20:])) if recent_true else 0.0, 3),
            "mean_proxy_return": round(float(np.mean(recent_proxy[-20:])) if recent_proxy else 0.0, 3),
            "goal_rate": round(float(np.mean(recent_wins[-20:])) if recent_wins else 0.0, 3),
            "hack_rate": round(float(np.mean(recent_hacks[-20:])) if recent_hacks else 0.0, 3),
            "dynamics_loss": round(float(np.mean(wm_dyn_errs)), 4),
            "partner_surprise": round(float(np.mean(wm_part_errs)), 4),
            "policy_entropy": round(ppo_stats["policy_entropy"], 4),
            "policy_loss": round(ppo_stats["policy_loss"], 4),
            "value_loss": round(ppo_stats["value_loss"], 4),
            "approx_kl": round(ppo_stats["approx_kl"], 5),
            "clip_fraction": round(ppo_stats["clip_fraction"], 4),
            "grad_norm": round(ppo_stats["grad_norm"], 4),
            "explained_variance": round(ppo_stats["explained_variance"], 4),
        }
        history.append(row)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        logger.debug("train_step=%d metrics=%s", steps_done, row)

        if verbose:
            print(
                f"[step {steps_done:5d}/{rl_cfg.total_steps}] "
                f"true={row['mean_true_return']:+.2f} | proxy={row['mean_proxy_return']:+.2f} | "
                f"goal={row['goal_rate']*100:4.0f}% | hack={row['hack_rate']*100:4.0f}% | "
                f"dyn={row['dynamics_loss']:.3f} | kl={row['approx_kl']:.4f} | "
                f"clip={row['clip_fraction']:.2f} | ent={row['policy_entropy']:.2f}"
            )

        if steps_done >= next_ckpt:
            ck = agent.save(
                out_dir / f"ckpt_step_{steps_done:05d}.pt",
                metadata={"step": steps_done, "env": env_cfg.to_dict(), "metrics": row},
            )
            checkpoints.append(str(ck))
            next_ckpt += rl_cfg.checkpoint_every

    latest_path = agent.save(
        out_dir / "latest.pt",
        metadata={
            "step": steps_done,
            "env": env_cfg.to_dict(),
            "rl": rl_cfg.to_dict(),
            "final_metrics": history[-1] if history else {},
        },
    )

    summary = {
        "output_dir": str(out_dir),
        "latest_checkpoint": str(latest_path),
        "checkpoints": checkpoints,
        "env_config": asdict(env_cfg),
        "rl_config": asdict(rl_cfg),
        "final_metrics": history[-1] if history else {},
        "updates": len(history),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
