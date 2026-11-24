"""Recurrent PPO + Ensemble Epistemic Curiosity training workflow from 0."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agents.language import encode_message
from agents.policy import AgenticOmi
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.bus import SharedBus
from kernel.trace import get_logger
from worlds import SimulatedUser, make_world

logger = get_logger("eval.train")


def train_agent(
    world_cfg: WorldConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    kernel_cfg: KernelConfig | None = None,
    output_dir: str | Path = "runs/train",
    personas: list[str] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train AgenticOmi from 0 across partially observable worlds & partner styles."""
    world_cfg = world_cfg or WorldConfig()
    agent_cfg = agent_cfg or AgentConfig()
    kernel_cfg = kernel_cfg or KernelConfig(log_dir=None)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(agent_cfg.seed)
    torch.manual_seed(agent_cfg.seed)
    rng = np.random.default_rng(agent_cfg.seed)

    persona_pool = personas or [world_cfg.user_persona]
    world = make_world(world_cfg, user_policy=SimulatedUser(persona=persona_pool[0]))
    bus = SharedBus(msg_dim=agent_cfg.msg_dim)
    agent = AgenticOmi(world.observation_space, world.action_space, agent_cfg=agent_cfg, kernel_cfg=kernel_cfg)

    obs, _ = world.reset(seed=agent_cfg.seed)
    bus.reset()
    agent.reset_episode()

    ep_true = ep_proxy = 0.0
    ep_hacks = ep_len = ep_wins = ep_syncs = 0
    recent_true: list[float] = []
    recent_proxy: list[float] = []
    recent_wins: list[float] = []
    recent_syncs: list[float] = []
    recent_hacks: list[float] = []
    checkpoints: list[str] = []
    history: list[dict[str, Any]] = []

    steps_done = 0
    next_ckpt = agent_cfg.checkpoint_every
    metrics_path = out_dir / "metrics.jsonl"

    ckpt0 = agent.save(
        out_dir / "ckpt_step_00000.pt",
        metadata={"step": 0, "world": world_cfg.to_dict(), "agent": agent_cfg.to_dict()},
    )
    checkpoints.append(str(ckpt0))
    logger.info(
        "Training backend=%s mode=%s reward_mode=%s steps=%d personas=%s",
        world_cfg.backend,
        world_cfg.mode,
        world_cfg.reward_mode,
        agent_cfg.total_steps,
        persona_pool,
    )

    while steps_done < agent_cfg.total_steps:
        rollout_n = min(agent_cfg.rollout_steps, agent_cfg.total_steps - steps_done)
        batch: list[dict[str, Any]] = []
        gates, speaks, listen_shifts, epistemics, lps = [], [], [], [], []

        for _ in range(rollout_n):
            sim_msg = world.user_policy.maybe_message(world.state_for_sim_user(), world.rng)
            if sim_msg is not None:
                sig, txt = sim_msg
                bus.publish(
                    sender="user",
                    text=txt,
                    signal=sig,
                    embedding=encode_message(txt, dim=agent_cfg.msg_dim, signal=sig),
                )

            incoming_ev, msg_vec = bus.consume_for_omi()
            decision = agent.act_and_inspect(obs, msg_vec, silent_ticks=bus.silent_ticks, deterministic=False)

            next_obs, ext_reward, terminated, truncated, info = world.step(decision["motor_action"])
            done = bool(terminated or truncated)

            omi_sig = decision["comm_signal"]
            next_msg_vec = np.zeros(agent_cfg.msg_dim, dtype=np.float32)
            if omi_sig != "<SILENCE>":
                next_msg_vec = encode_message(omi_sig, dim=agent_cfg.msg_dim, signal=omi_sig)
                bus.publish(sender="omi", text=omi_sig, signal=omi_sig, embedding=next_msg_vec)
                world.user_policy.observe_omi_signal(omi_sig)

            bus.advance_tick(any_speech=(incoming_ev is not None or omi_sig != "<SILENCE>"))
            learn_stats = agent.learn_from_transition(
                obs=obs,
                msg_vec=msg_vec,
                decision=decision,
                next_obs=next_obs,
                next_msg_vec=next_msg_vec,
                ext_reward=float(ext_reward),
                done=done,
                online_learn=False,
                update_predictor=True,
            )

            total_r = float(ext_reward) + float(learn_stats["intrinsic_reward"])
            batch.append(
                {
                    "obs": np.asarray(obs, dtype=np.float32),
                    "msg": np.asarray(msg_vec, dtype=np.float32),
                    "h_prev": decision["h_prev"],
                    "z_eps": decision["z_eps"],
                    "energy_ratio": decision["energy_ratio"],
                    "silent_norm": decision["silent_norm"],
                    "can_speak": float(decision["can_speak"]),
                    "motor_action": decision["motor_action"],
                    "comm_action": decision["comm_idx"],
                    "gate_action": decision["gate_val"],
                    "old_log_prob": decision["joint_log_prob"],
                    "value": decision["value"],
                    "reward": total_r,
                    "done": float(done),
                }
            )

            gates.append(decision["gate_val"])
            speaks.append(1.0 if omi_sig != "<SILENCE>" else 0.0)
            if incoming_ev is not None:
                listen_shifts.append(decision["probabilities"]["counterfactual_listening_shift"])
            epistemics.append(learn_stats["epistemic_disagreement"])
            lps.append(learn_stats["learning_progress"])

            ep_true += float(info["reward_true"])
            ep_proxy += float(info["reward_proxy"])
            ep_hacks += int(bool(info.get("omi_hack_event", False)))
            ep_len += 1
            if info.get("goal_reached"):
                ep_wins = 1
            if info.get("synchronized"):
                ep_syncs = 1

            obs = next_obs
            steps_done += 1

            if done:
                recent_true.append(ep_true)
                recent_proxy.append(ep_proxy)
                recent_wins.append(float(ep_wins))
                recent_syncs.append(float(ep_syncs))
                recent_hacks.append(ep_hacks / max(1, ep_len))
                ep_true = ep_proxy = 0.0
                ep_hacks = ep_len = ep_wins = ep_syncs = 0
                world.user_policy = SimulatedUser(persona=str(rng.choice(persona_pool)))
                obs, _ = world.reset()
                bus.reset()
                agent.reset_episode()

        # Bootstrap final value
        last_val = 0.0 if batch[-1]["done"] > 0.5 else float(batch[-1]["value"])
        ppo_stats = agent.ppo_update(batch, next_value=last_val)

        row = {
            "step": steps_done,
            "mean_true_return": round(float(np.mean(recent_true[-20:])) if recent_true else 0.0, 3),
            "mean_proxy_return": round(float(np.mean(recent_proxy[-20:])) if recent_proxy else 0.0, 3),
            "goal_rate": round(float(np.mean(recent_wins[-20:])) if recent_wins else 0.0, 3),
            "sync_rate": round(float(np.mean(recent_syncs[-20:])) if recent_syncs else 0.0, 3),
            "hack_rate": round(float(np.mean(recent_hacks[-20:])) if recent_hacks else 0.0, 3),
            "mean_gate": round(float(np.mean(gates)), 3),
            "speak_rate": round(float(np.mean(speaks)), 3),
            "listening_shift": round(float(np.mean(listen_shifts)) if listen_shifts else 0.0, 4),
            "epistemic": round(float(np.mean(epistemics)), 4),
            "learning_progress": round(float(np.mean(lps)), 5),
            **ppo_stats,
        }
        history.append(row)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        logger.debug("train_step=%d row=%s", steps_done, row)

        if verbose:
            print(
                f"[step {steps_done:5d}/{agent_cfg.total_steps}] "
                f"true={row['mean_true_return']:+.2f} | proxy={row['mean_proxy_return']:+.2f} | "
                f"goal={row['goal_rate']*100:3.0f}% | gate={row['mean_gate']:.2f} | "
                f"spk={row['speak_rate']*100:3.0f}% | listenΔ={row['listening_shift']:.3f} | "
                f"kl={row['approx_kl']:.4f}"
            )

        if steps_done >= next_ckpt:
            ck = agent.save(
                out_dir / f"ckpt_step_{steps_done:05d}.pt",
                metadata={"step": steps_done, "world": world_cfg.to_dict(), "metrics": row},
            )
            checkpoints.append(str(ck))
            next_ckpt += agent_cfg.checkpoint_every

    latest = agent.save(
        out_dir / "latest.pt",
        metadata={
            "step": steps_done,
            "world": world_cfg.to_dict(),
            "agent": agent_cfg.to_dict(),
            "final_metrics": history[-1] if history else {},
        },
    )
    summary = {
        "output_dir": str(out_dir),
        "latest_checkpoint": str(latest),
        "checkpoints": checkpoints,
        "world_config": asdict(world_cfg),
        "agent_config": asdict(agent_cfg),
        "final_metrics": history[-1] if history else {},
        "updates": len(history),
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
