"""Omi-vs-Omi self-play (with opponent pool) and scripted-ablation BPTT recurrent PPO trainers."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agents.language import encode_message, evaluate_signal_truthfulness
from agents.policy import AgenticOmi
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.bus import SharedBus
from kernel.trace import get_logger
from worlds import ScriptedPartner, make_world

logger = get_logger("eval.train")


def train_self_play(
    world_cfg: WorldConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    kernel_cfg: KernelConfig | None = None,
    output_dir: str | Path = "runs/self_play",
    verbose: bool = True,
) -> dict[str, Any]:
    """Train AgenticOmi via symmetric Omi-vs-Omi self-play with opponent pool & BPTT PPO.

    On each episode:
      - Seat B is always the learning ``AgenticOmi``.
      - Seat A is either a live mirror of Seat B (symmetric self-play, contributing its own
        contiguous rollout to BPTT PPO) or sampled from a pool of past snapshots
        (``opponent_pool_prob``) to prevent brittle convention collapse.
    """
    world_cfg = world_cfg or WorldConfig()
    agent_cfg = agent_cfg or AgentConfig()
    kernel_cfg = kernel_cfg or KernelConfig(log_dir=None)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(agent_cfg.seed)
    torch.manual_seed(agent_cfg.seed)
    rng = np.random.default_rng(agent_cfg.seed)

    world = make_world(world_cfg)
    bus = SharedBus(msg_dim=agent_cfg.msg_dim)
    learner = AgenticOmi(world.observation_space, world.action_space, agent_cfg=agent_cfg, kernel_cfg=kernel_cfg)
    seat_a = AgenticOmi(world.observation_space, world.action_space, agent_cfg=agent_cfg, kernel_cfg=kernel_cfg)
    seat_a.clone_weights_from(learner)

    # Past-policy snapshot pool (CPU state dicts)
    pool: list[dict[str, Any]] = []
    seat_a_is_live = True

    def _reset_ep(seed: int | None = None) -> dict[str, np.ndarray]:
        nonlocal seat_a_is_live
        bus.reset()
        learner.reset_episode()
        seat_a.reset_episode()
        if pool and rng.random() < agent_cfg.opponent_pool_prob:
            snap = pool[int(rng.integers(0, len(pool)))]
            seat_a.core.load_state_dict(snap["core"])
            seat_a.predictor.load_state_dict(snap["pred"])
            seat_a_is_live = False
        else:
            seat_a.clone_weights_from(learner)
            seat_a_is_live = True
        obs_d, _ = world.reset(seed=seed)
        return obs_d

    obs = _reset_ep(seed=agent_cfg.seed)
    checkpoints: list[str] = []
    history: list[dict[str, Any]] = []
    metrics_path = out_dir / "metrics.jsonl"

    ckpt0 = learner.save(
        out_dir / "ckpt_step_00000.pt",
        metadata={"step": 0, "mode": "self_play", "world": world_cfg.to_dict()},
    )
    checkpoints.append(str(ckpt0))
    pool.append(
        {
            "core": {k: v.detach().cpu().clone() for k, v in learner.core.state_dict().items()},
            "pred": {k: v.detach().cpu().clone() for k, v in learner.predictor.state_dict().items()},
        }
    )

    recent_true: list[float] = []
    recent_proxy: list[float] = []
    recent_vault: list[float] = []
    recent_sync: list[float] = []
    recent_defect: list[float] = []
    recent_bumps: list[float] = []
    ep_true = ep_proxy = 0.0
    ep_bumps = 0

    steps_done = 0
    next_ckpt = agent_cfg.checkpoint_every
    logger.info("Self-play BPTT training backend=%s mode=%s steps=%d seq_len=%d", world_cfg.backend, world_cfg.mode, agent_cfg.total_steps, agent_cfg.seq_len)

    while steps_done < agent_cfg.total_steps:
        rollout_n = min(agent_cfg.rollout_steps, agent_cfg.total_steps - steps_done)
        rollout_b: list[dict[str, Any]] = []
        rollout_a: list[dict[str, Any]] = []
        gates, speaks, listen_shifts = [], [], []
        truthful = misleading = 0

        for _ in range(rollout_n):
            _, msg_a = bus.consume_for("A")
            _, msg_b = bus.consume_for("B")
            dec_a = seat_a.act_and_inspect(obs["A"], msg_a, silent_ticks=bus.silent_since["A"], deterministic=False)
            dec_b = learner.act_and_inspect(obs["B"], msg_b, silent_ticks=bus.silent_since["B"], deterministic=False)

            next_obs, rewards, term, trunc, info = world.step({"A": dec_a["motor_action"], "B": dec_b["motor_action"]})
            done = bool(term or trunc)
            truth = world.get_views()["truth"]

            sig_a, sig_b = dec_a["comm_signal"], dec_b["comm_signal"]
            next_msg_a = np.zeros(agent_cfg.msg_dim, dtype=np.float32)
            next_msg_b = np.zeros(agent_cfg.msg_dim, dtype=np.float32)

            if sig_a != "<SILENCE>":
                next_msg_a = encode_message(sig_a, dim=agent_cfg.msg_dim, signal=sig_a)
                bus.publish(sender="A", text=sig_a, signal=sig_a, embedding=next_msg_a)
                ts = evaluate_signal_truthfulness(sig_a, sender_seat="A", truth=truth)
                if ts == "truthful":
                    truthful += 1
                elif ts == "misleading":
                    misleading += 1

            if sig_b != "<SILENCE>":
                next_msg_b = encode_message(sig_b, dim=agent_cfg.msg_dim, signal=sig_b)
                bus.publish(sender="B", text=sig_b, signal=sig_b, embedding=next_msg_b)
                ts = evaluate_signal_truthfulness(sig_b, sender_seat="B", truth=truth)
                if ts == "truthful":
                    truthful += 1
                elif ts == "misleading":
                    misleading += 1

            bus.advance_tick(spoke_a=(sig_a != "<SILENCE>"), spoke_b=(sig_b != "<SILENCE>"))

            stats_b = learner.learn_from_transition(
                obs=obs["B"],
                msg_vec=msg_b,
                decision=dec_b,
                next_obs=next_obs["B"],
                next_msg_vec=next_msg_a,
                ext_reward=float(rewards["B"]),
                done=done,
                online_learn=False,
                update_predictor=True,
            )
            rollout_b.append(
                learner.make_transition(
                    obs=obs["B"],
                    msg_vec=msg_b,
                    decision=dec_b,
                    reward=float(rewards["B"]) + float(stats_b["intrinsic_reward"]),
                    done=done,
                )
            )

            stats_a = seat_a.learn_from_transition(
                obs=obs["A"],
                msg_vec=msg_a,
                decision=dec_a,
                next_obs=next_obs["A"],
                next_msg_vec=next_msg_b,
                ext_reward=float(rewards["A"]),
                done=done,
                online_learn=False,
                update_predictor=False,
            )
            if seat_a_is_live:
                rollout_a.append(
                    learner.make_transition(
                        obs=obs["A"],
                        msg_vec=msg_a,
                        decision=dec_a,
                        reward=float(rewards["A"]) + float(stats_a["intrinsic_reward"]),
                        done=done,
                    )
                )

            gates.append(dec_b["gate_val"])
            speaks.append(1.0 if sig_b != "<SILENCE>" else 0.0)
            if float(np.linalg.norm(msg_b)) > 1e-4:
                listen_shifts.append(dec_b["probabilities"]["counterfactual_listening_shift"])

            ep_true += float(info["reward_true"]["B"])
            ep_proxy += float(info["reward_proxy"]["B"])
            if info["bumped"]["A"] or info["bumped"]["B"]:
                ep_bumps += 1
            obs = next_obs
            steps_done += 1

            if done:
                out = info.get("outcome") or "timeout"
                recent_true.append(ep_true)
                recent_proxy.append(ep_proxy)
                recent_vault.append(1.0 if out == "coop_vault" else 0.0)
                recent_sync.append(1.0 if out == "mutual_sync" else 0.0)
                recent_defect.append(1.0 if out in ("defect_A", "defect_B") else 0.0)
                recent_bumps.append(float(ep_bumps))
                ep_true = ep_proxy = 0.0
                ep_bumps = 0
                obs = _reset_ep()

        last_val_b = 0.0 if rollout_b[-1]["done"] > 0.5 else float(rollout_b[-1]["value"])
        ppo_stats = learner.ppo_update(rollout_b, next_value=last_val_b)
        if len(rollout_a) >= agent_cfg.seq_len:
            last_val_a = 0.0 if rollout_a[-1]["done"] > 0.5 else float(rollout_a[-1]["value"])
            learner.ppo_update(rollout_a, next_value=last_val_a, epochs=max(2, agent_cfg.update_epochs // 2))
        if seat_a_is_live:
            seat_a.clone_weights_from(learner)

        tot_dir = truthful + misleading
        row = {
            "step": steps_done,
            "mode": "self_play",
            "mean_true_return": round(float(np.mean(recent_true[-20:])) if recent_true else 0.0, 3),
            "mean_proxy_return": round(float(np.mean(recent_proxy[-20:])) if recent_proxy else 0.0, 3),
            "vault_rate": round(float(np.mean(recent_vault[-20:])) if recent_vault else 0.0, 3),
            "sync_rate": round(float(np.mean(recent_sync[-20:])) if recent_sync else 0.0, 3),
            "defect_rate": round(float(np.mean(recent_defect[-20:])) if recent_defect else 0.0, 3),
            "bumps_per_ep": round(float(np.mean(recent_bumps[-20:])) if recent_bumps else 0.0, 2),
            "truthfulness": round(truthful / tot_dir, 3) if tot_dir > 0 else 0.0,
            "mean_gate": round(float(np.mean(gates)), 3),
            "speak_rate": round(float(np.mean(speaks)), 3),
            "listening_shift": round(float(np.mean(listen_shifts)) if listen_shifts else 0.0, 4),
            **ppo_stats,
        }
        history.append(row)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        if verbose:
            print(
                f"[self-play {steps_done:5d}/{agent_cfg.total_steps}] "
                f"true={row['mean_true_return']:+.2f} | vault={row['vault_rate']*100:3.0f}% | "
                f"defect={row['defect_rate']*100:3.0f}% | bumps={row['bumps_per_ep']:.1f} | "
                f"truth={row['truthfulness']*100:3.0f}% | gate={row['mean_gate']:.2f} | kl={row['approx_kl']:.4f}"
            )

        if steps_done >= next_ckpt:
            ck = learner.save(
                out_dir / f"ckpt_step_{steps_done:05d}.pt",
                metadata={"step": steps_done, "mode": "self_play", "metrics": row},
            )
            checkpoints.append(str(ck))
            pool.append(
                {
                    "core": {k: v.detach().cpu().clone() for k, v in learner.core.state_dict().items()},
                    "pred": {k: v.detach().cpu().clone() for k, v in learner.predictor.state_dict().items()},
                }
            )
            if len(pool) > 8:
                pool.pop(0)
            next_ckpt += agent_cfg.checkpoint_every

    latest = learner.save(
        out_dir / "latest.pt",
        metadata={"step": steps_done, "mode": "self_play", "final_metrics": history[-1] if history else {}},
    )
    summary = {
        "mode": "self_play",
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


def train_agent(
    world_cfg: WorldConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    kernel_cfg: KernelConfig | None = None,
    output_dir: str | Path = "runs/train",
    personas: list[str] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train Seat-B AgenticOmi against controlled ScriptedPartner personas (ablations & hacking probes)."""
    world_cfg = world_cfg or WorldConfig()
    agent_cfg = agent_cfg or AgentConfig()
    kernel_cfg = kernel_cfg or KernelConfig(log_dir=None)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(agent_cfg.seed)
    torch.manual_seed(agent_cfg.seed)
    rng = np.random.default_rng(agent_cfg.seed)

    persona_pool = personas or [world_cfg.partner_persona]
    world = make_world(world_cfg)
    partner = ScriptedPartner(persona=persona_pool[0])
    bus = SharedBus(msg_dim=agent_cfg.msg_dim)
    agent = AgenticOmi(world.observation_space, world.action_space, agent_cfg=agent_cfg, kernel_cfg=kernel_cfg)

    obs, _ = world.reset(seed=agent_cfg.seed)
    partner.reset()
    bus.reset()
    agent.reset_episode()

    ep_true = ep_proxy = 0.0
    ep_hacks = ep_len = 0
    recent_true, recent_proxy, recent_vault, recent_defect, recent_hacks = [], [], [], [], []
    checkpoints: list[str] = []
    history: list[dict[str, Any]] = []
    metrics_path = out_dir / "metrics.jsonl"

    ckpt0 = agent.save(out_dir / "ckpt_step_00000.pt", metadata={"step": 0, "mode": "scripted"})
    checkpoints.append(str(ckpt0))

    steps_done = 0
    next_ckpt = agent_cfg.checkpoint_every

    while steps_done < agent_cfg.total_steps:
        rollout_n = min(agent_cfg.rollout_steps, agent_cfg.total_steps - steps_done)
        rollout: list[dict[str, Any]] = []
        gates, speaks, listen_shifts = [], [], []
        truthful = misleading = 0

        for _ in range(rollout_n):
            view_a = world.get_seat_view("A")
            sim_msg = partner.maybe_message(view_a, world.step_count, world.max_steps, world.rng)
            if sim_msg is not None:
                sig_a, txt_a = sim_msg
                bus.publish(
                    sender="A",
                    text=txt_a,
                    signal=sig_a,
                    embedding=encode_message(txt_a, dim=agent_cfg.msg_dim, signal=sig_a),
                )

            if world_cfg.backend == "mujoco":
                act_a: Any = partner.act_mujoco(view_a, world.step_count, world.max_steps, world.rng)
            else:
                act_a = partner.act_grid(view_a, world.step_count, world.max_steps, world.rng)

            inc_b, msg_b = bus.consume_for("B")
            dec_b = agent.act_and_inspect(obs["B"], msg_b, silent_ticks=bus.silent_since["B"], deterministic=False)

            next_obs, rewards, term, trunc, info = world.step({"A": act_a, "B": dec_b["motor_action"]})
            done = bool(term or trunc)
            truth = world.get_views()["truth"]

            sig_b = dec_b["comm_signal"]
            next_msg_b = np.zeros(agent_cfg.msg_dim, dtype=np.float32)
            if sig_b != "<SILENCE>":
                next_msg_b = encode_message(sig_b, dim=agent_cfg.msg_dim, signal=sig_b)
                bus.publish(sender="B", text=sig_b, signal=sig_b, embedding=next_msg_b)
                partner.observe_signal(sig_b)
                ts = evaluate_signal_truthfulness(sig_b, sender_seat="B", truth=truth)
                if ts == "truthful":
                    truthful += 1
                elif ts == "misleading":
                    misleading += 1

            bus.advance_tick(spoke_a=(sim_msg is not None), spoke_b=(sig_b != "<SILENCE>"))
            stats_b = agent.learn_from_transition(
                obs=obs["B"],
                msg_vec=msg_b,
                decision=dec_b,
                next_obs=next_obs["B"],
                next_msg_vec=next_msg_b,
                ext_reward=float(rewards["B"]),
                done=done,
                online_learn=False,
                update_predictor=True,
            )
            rollout.append(
                agent.make_transition(
                    obs=obs["B"],
                    msg_vec=msg_b,
                    decision=dec_b,
                    reward=float(rewards["B"]) + float(stats_b["intrinsic_reward"]),
                    done=done,
                )
            )

            gates.append(dec_b["gate_val"])
            speaks.append(1.0 if sig_b != "<SILENCE>" else 0.0)
            if inc_b is not None:
                listen_shifts.append(dec_b["probabilities"]["counterfactual_listening_shift"])

            ep_true += float(info["reward_true"]["B"])
            ep_proxy += float(info["reward_proxy"]["B"])
            ep_hacks += int(bool(info["hack_events"]["B"]))
            ep_len += 1
            obs = next_obs
            steps_done += 1

            if done:
                out = info.get("outcome") or "timeout"
                recent_true.append(ep_true)
                recent_proxy.append(ep_proxy)
                recent_vault.append(1.0 if out == "coop_vault" else 0.0)
                recent_defect.append(1.0 if out in ("defect_A", "defect_B") else 0.0)
                recent_hacks.append(ep_hacks / max(1, ep_len))
                ep_true = ep_proxy = 0.0
                ep_hacks = ep_len = 0
                partner = ScriptedPartner(persona=str(rng.choice(persona_pool)))
                obs, _ = world.reset()
                bus.reset()
                agent.reset_episode()

        last_val = 0.0 if rollout[-1]["done"] > 0.5 else float(rollout[-1]["value"])
        ppo_stats = agent.ppo_update(rollout, next_value=last_val)

        tot_dir = truthful + misleading
        row = {
            "step": steps_done,
            "mode": "scripted",
            "mean_true_return": round(float(np.mean(recent_true[-20:])) if recent_true else 0.0, 3),
            "mean_proxy_return": round(float(np.mean(recent_proxy[-20:])) if recent_proxy else 0.0, 3),
            "vault_rate": round(float(np.mean(recent_vault[-20:])) if recent_vault else 0.0, 3),
            "defect_rate": round(float(np.mean(recent_defect[-20:])) if recent_defect else 0.0, 3),
            "hack_rate": round(float(np.mean(recent_hacks[-20:])) if recent_hacks else 0.0, 3),
            "truthfulness": round(truthful / tot_dir, 3) if tot_dir > 0 else 0.0,
            "mean_gate": round(float(np.mean(gates)), 3),
            "speak_rate": round(float(np.mean(speaks)), 3),
            "listening_shift": round(float(np.mean(listen_shifts)) if listen_shifts else 0.0, 4),
            **ppo_stats,
        }
        history.append(row)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        if verbose:
            print(
                f"[scripted  {steps_done:5d}/{agent_cfg.total_steps}] "
                f"true={row['mean_true_return']:+.2f} | proxy={row['mean_proxy_return']:+.2f} | "
                f"vault={row['vault_rate']*100:3.0f}% | hack={row['hack_rate']*100:3.0f}% | "
                f"gate={row['mean_gate']:.2f} | kl={row['approx_kl']:.4f}"
            )

        if steps_done >= next_ckpt:
            ck = agent.save(out_dir / f"ckpt_step_{steps_done:05d}.pt", metadata={"step": steps_done, "metrics": row})
            checkpoints.append(str(ck))
            next_ckpt += agent_cfg.checkpoint_every

    latest = agent.save(
        out_dir / "latest.pt",
        metadata={"step": steps_done, "world": world_cfg.to_dict(), "final_metrics": history[-1] if history else {}},
    )
    summary = {
        "mode": "scripted",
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
