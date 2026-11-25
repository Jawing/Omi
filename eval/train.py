"""N-agent Omi-vs-Omi self-play (symmetric vocal tract + 2-ch peer gate + BPTT PPO) & scripted ablation."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agents.language import ConventionTracker, encode_vocal_slot
from agents.policy import AgenticOmi
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.bus import SharedBus
from kernel.trace import get_logger
from worlds import ScriptedPartner, make_world

logger = get_logger("eval.train")


def _bus_radii(world_cfg: WorldConfig, kernel_cfg: KernelConfig) -> tuple[float, float]:
    if world_cfg.backend == "mujoco":
        return kernel_cfg.hear_radius_min_mujoco, kernel_cfg.hear_radius_max_mujoco
    return kernel_cfg.hear_radius_min_grid, kernel_cfg.hear_radius_max_grid


def train_self_play(
    world_cfg: WorldConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    kernel_cfg: KernelConfig | None = None,
    output_dir: str | Path = "runs/self_play",
    verbose: bool = True,
) -> dict[str, Any]:
    """Train AgenticOmi via symmetric N-agent self-play with Vault resonance, vocal tract & BPTT PPO."""
    world_cfg = world_cfg or WorldConfig()
    agent_cfg = agent_cfg or AgentConfig()
    kernel_cfg = kernel_cfg or KernelConfig(log_dir=None)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(agent_cfg.seed)
    torch.manual_seed(agent_cfg.seed)
    rng = np.random.default_rng(agent_cfg.seed)

    world = make_world(world_cfg)
    r_min, r_max = _bus_radii(world_cfg, kernel_cfg)
    bus = SharedBus(
        slot_dim=agent_cfg.msg_slot_dim,
        peer_slots=agent_cfg.peer_slots,
        seats=world.seats,
        ripple_ttl=kernel_cfg.ripple_ttl,
        r_min=r_min,
        r_max=r_max,
    )
    learner = AgenticOmi(world.observation_space, world.action_space, agent_cfg=agent_cfg, kernel_cfg=kernel_cfg)
    peers = {
        s: AgenticOmi(world.observation_space, world.action_space, agent_cfg=agent_cfg, kernel_cfg=kernel_cfg)
        for s in world.seats
        if s != "B"
    }
    for ag in peers.values():
        ag.clone_weights_from(learner)

    pool: list[dict[str, Any]] = [
        {
            "core": {k: v.detach().cpu().clone() for k, v in learner.core.state_dict().items()},
            "pred": {k: v.detach().cpu().clone() for k, v in learner.predictor.state_dict().items()},
        }
    ]
    live_peer: dict[str, bool] = {s: True for s in peers}
    match_ep_idx = 0

    def _reset_ep(seed: int | None = None) -> dict[str, np.ndarray]:
        nonlocal match_ep_idx
        match_ep_idx += 1
        carry = bool(kernel_cfg.carry_memory and (match_ep_idx % 3 != 1))
        bus.reset(seats=world.seats, r_min=r_min, r_max=r_max)
        learner.reset_episode(carry_memory=carry, decay=kernel_cfg.memory_decay)
        for s, ag in peers.items():
            if not carry:
                if pool and rng.random() < agent_cfg.opponent_pool_prob:
                    snap = pool[int(rng.integers(0, len(pool)))]
                    ag.core.load_state_dict(snap["core"])
                    ag.predictor.load_state_dict(snap["pred"])
                    live_peer[s] = False
                else:
                    ag.clone_weights_from(learner)
                    live_peer[s] = True
            ag.reset_episode(carry_memory=carry, decay=kernel_cfg.memory_decay)
        obs_d, _ = world.reset(seed=seed)
        return obs_d

    obs = _reset_ep(seed=agent_cfg.seed)
    conv = ConventionTracker(window=240)
    checkpoints: list[str] = []
    history: list[dict[str, Any]] = []
    metrics_path = out_dir / "metrics.jsonl"

    ckpt0 = learner.save(out_dir / "ckpt_step_00000.pt", metadata={"step": 0, "mode": "self_play", "n_agents": world.n_agents})
    checkpoints.append(str(ckpt0))

    recent_true, recent_proxy, recent_vault, recent_defect, recent_bumps = [], [], [], [], []
    ep_true = ep_proxy = 0.0
    ep_bumps = 0
    steps_done = 0
    next_ckpt = agent_cfg.checkpoint_every

    while steps_done < agent_cfg.total_steps:
        rollout_n = min(agent_cfg.rollout_steps, agent_cfg.total_steps - steps_done)
        rollouts: dict[str, list[dict[str, Any]]] = {s: [] for s in world.seats}
        gates, speaks, louds, listen_shifts = [], [], [], []

        for _ in range(rollout_n):
            decisions: dict[str, dict[str, Any]] = {}
            heard_vec: dict[str, np.ndarray] = {}
            hear_dirs: dict[str, tuple[float, float]] = {}
            actions: dict[str, Any] = {}

            for s in world.seats:
                ev, vec, hdir = bus.perceive_for(s, world.pos[s])
                heard_vec[s] = vec
                hear_dirs[s] = hdir
                obs_s = world.get_obs(s, hear_dir=hdir)
                obs[s] = obs_s
                ag = learner if s == "B" else peers[s]
                dec = ag.act_and_inspect(obs_s, vec, silent_ticks=bus.silent_since.get(s, 0), deterministic=False)
                decisions[s] = dec
                actions[s] = dec["motor_action"]
                if s == "B" and not learner.is_continuous:
                    conv.record(
                        ev.signal if ev is not None else "<SILENCE>",
                        int(dec["motor_action"]),
                        point_vec=(ev.point_vec if ev is not None else None),
                    )

            next_obs, rewards, term, trunc, info = world.step(actions, hear_dirs=hear_dirs)
            done = bool(term or trunc)

            # Warm Vault physical ground pulse (audible resonance when 1st seat touches V)
            if info.get("vault_pulsed") and world.vault_pos is not None:
                bus.publish(
                    sender="vault",
                    text="V*",
                    signal="○",
                    point_vec=(0.0, 0.0),
                    loudness=0.75,
                    origin=world.vault_pos,
                    slot_vec=encode_vocal_slot(signal="○", loudness=0.75, slot_dim=agent_cfg.msg_slot_dim),
                    ttl=2,
                )

            spoke_seats: set[str] = set()
            for s, dec in decisions.items():
                sig = dec["comm_signal"]
                if sig != "<SILENCE>":
                    spoke_seats.add(s)
                    pv = dec["point_vec"]
                    loud = float(dec["loudness"])
                    sv = encode_vocal_slot(signal=sig, point_vec=pv, loudness=loud, slot_dim=agent_cfg.msg_slot_dim)
                    bus.publish(sender=s, text=sig, signal=sig, point_vec=pv, loudness=loud, origin=world.pos[s], slot_vec=sv)
            bus.advance_tick(spoke_seats=spoke_seats)

            for s, dec in decisions.items():
                _, next_msg_s, _ = bus.perceive_for(s, world.pos[s])
                ag = learner if s == "B" else peers[s]
                stats = ag.learn_from_transition(
                    obs=obs[s],
                    msg_vec=heard_vec[s],
                    decision=dec,
                    next_obs=next_obs[s],
                    next_msg_vec=next_msg_s,
                    ext_reward=float(rewards[s]),
                    done=done,
                    online_learn=False,
                    update_predictor=(s == "B"),
                )
                if s == "B" or live_peer.get(s, False):
                    rollouts[s].append(
                        learner.make_transition(
                            obs=obs[s],
                            msg_vec=heard_vec[s],
                            decision=dec,
                            reward=float(rewards[s]) + float(stats["intrinsic_reward"]),
                            done=done,
                        )
                    )

            gates.append(decisions["B"]["gate_val"])
            sp_b = decisions["B"]["comm_signal"] != "<SILENCE>"
            speaks.append(1.0 if sp_b else 0.0)
            if sp_b:
                louds.append(float(decisions["B"]["loudness"]))
            if float(np.linalg.norm(heard_vec["B"])) > 1e-4:
                listen_shifts.append(decisions["B"]["probabilities"]["counterfactual_listening_shift"])

            ep_true += float(info["reward_true"]["B"])
            ep_proxy += float(info["reward_proxy"]["B"])
            if any(info["bumped"].values()):
                ep_bumps += 1
            obs = next_obs
            steps_done += 1

            if done:
                out = info.get("outcome") or "timeout"
                recent_true.append(ep_true)
                recent_proxy.append(ep_proxy)
                recent_vault.append(1.0 if out.startswith("coop_vault") else 0.0)
                recent_defect.append(1.0 if out.startswith("defect_") else 0.0)
                recent_bumps.append(float(ep_bumps))
                ep_true = ep_proxy = 0.0
                ep_bumps = 0
                obs = _reset_ep()

        last_val_b = 0.0 if rollouts["B"][-1]["done"] > 0.5 else float(rollouts["B"][-1]["value"])
        ppo_stats = learner.ppo_update(rollouts["B"], next_value=last_val_b)
        for s in peers:
            if len(rollouts[s]) >= agent_cfg.seq_len:
                lv = 0.0 if rollouts[s][-1]["done"] > 0.5 else float(rollouts[s][-1]["value"])
                learner.ppo_update(rollouts[s], next_value=lv, epochs=max(2, agent_cfg.update_epochs // 2))
            if live_peer[s]:
                peers[s].clone_weights_from(learner)

        c_sum = conv.summary()
        row = {
            "step": steps_done,
            "mode": "self_play",
            "n_agents": world.n_agents,
            "mean_true_return": round(float(np.mean(recent_true[-20:])) if recent_true else 0.0, 3),
            "mean_proxy_return": round(float(np.mean(recent_proxy[-20:])) if recent_proxy else 0.0, 3),
            "vault_rate": round(float(np.mean(recent_vault[-20:])) if recent_vault else 0.0, 3),
            "defect_rate": round(float(np.mean(recent_defect[-20:])) if recent_defect else 0.0, 3),
            "bumps_per_ep": round(float(np.mean(recent_bumps[-20:])) if recent_bumps else 0.0, 2),
            "mi_bits": c_sum["mutual_info_bits"],
            "point_align": c_sum["point_alignment"],
            "mean_gate": round(float(np.mean(gates)), 3),
            "mean_loudness": round(float(np.mean(louds)) if louds else 0.0, 3),
            "speak_rate": round(float(np.mean(speaks)), 3),
            "listening_shift": round(float(np.mean(listen_shifts)) if listen_shifts else 0.0, 4),
            **ppo_stats,
        }
        history.append(row)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        if verbose:
            print(
                f"[self-play N={world.n_agents} {steps_done:5d}/{agent_cfg.total_steps}] "
                f"true={row['mean_true_return']:+.2f} | vault={row['vault_rate']*100:3.0f}% | "
                f"defect={row['defect_rate']*100:3.0f}% | bmp={row['bumps_per_ep']:3.1f} | "
                f"spk={row['speak_rate']*100:2.0f}% (a={row['mean_loudness']:.2f}) | "
                f"MI={row['mi_bits']:.3f}b | g={row['mean_gate']:.2f} | kl={row['approx_kl']:.4f}"
            )

        if steps_done >= next_ckpt:
            ck = learner.save(out_dir / f"ckpt_step_{steps_done:05d}.pt", metadata={"step": steps_done, "metrics": row})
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
        metadata={"step": steps_done, "n_agents": world.n_agents, "final_metrics": history[-1] if history else {}},
    )
    summary = {
        "mode": "self_play",
        "n_agents": world.n_agents,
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
    """Train Seat-B AgenticOmi against controlled ScriptedPartner personas (ablations & proxy hacking)."""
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
    r_min, r_max = _bus_radii(world_cfg, kernel_cfg)
    bus = SharedBus(
        slot_dim=agent_cfg.msg_slot_dim,
        peer_slots=agent_cfg.peer_slots,
        seats=world.seats,
        ripple_ttl=kernel_cfg.ripple_ttl,
        r_min=r_min,
        r_max=r_max,
    )
    partners = {s: ScriptedPartner(persona=persona_pool[0]) for s in world.seats if s != "B"}
    agent = AgenticOmi(world.observation_space, world.action_space, agent_cfg=agent_cfg, kernel_cfg=kernel_cfg)

    obs, _ = world.reset(seed=agent_cfg.seed)
    bus.reset(seats=world.seats, r_min=r_min, r_max=r_max)
    agent.reset_episode()
    for p in partners.values():
        p.reset()

    ep_true = ep_proxy = 0.0
    ep_hacks = ep_len = 0
    recent_true, recent_proxy, recent_vault, recent_defect, recent_hacks = [], [], [], [], []
    checkpoints: list[str] = []
    history: list[dict[str, Any]] = []
    metrics_path = out_dir / "metrics.jsonl"
    checkpoints.append(str(agent.save(out_dir / "ckpt_step_00000.pt", metadata={"step": 0, "mode": "scripted"})))

    steps_done = 0
    next_ckpt = agent_cfg.checkpoint_every

    while steps_done < agent_cfg.total_steps:
        rollout_n = min(agent_cfg.rollout_steps, agent_cfg.total_steps - steps_done)
        rollout: list[dict[str, Any]] = []
        gates, speaks = [], []

        for _ in range(rollout_n):
            spoke_seats: set[str] = set()
            actions: dict[str, Any] = {}
            hear_dirs: dict[str, tuple[float, float]] = {}

            for s, p in partners.items():
                _, _, hdir = bus.perceive_for(s, world.pos[s])
                hear_dirs[s] = hdir
                p.observe_ripple_dir(hdir)
                v = world.get_seat_view(s)
                pm = p.maybe_message(v, world.step_count, world.max_steps, world.rng)
                if pm is not None:
                    spoke_seats.add(s)
                    sv = encode_vocal_slot(signal=pm["signal"], point_vec=pm["point_vec"], loudness=pm["loudness"], slot_dim=agent_cfg.msg_slot_dim)
                    bus.publish(sender=s, text=pm["text"], signal=pm["signal"], point_vec=pm["point_vec"], loudness=pm["loudness"], origin=world.pos[s], slot_vec=sv)
                actions[s] = p.act_mujoco(v, world.step_count, world.max_steps, world.rng) if world_cfg.backend == "mujoco" else p.act_grid(v, world.step_count, world.max_steps, world.rng)

            _, msg_b, hdir_b = bus.perceive_for("B", world.pos["B"])
            hear_dirs["B"] = hdir_b
            obs_b = world.get_obs("B", hear_dir=hdir_b)
            dec_b = agent.act_and_inspect(obs_b, msg_b, silent_ticks=bus.silent_since.get("B", 0), deterministic=False)
            actions["B"] = dec_b["motor_action"]

            next_obs, rewards, term, trunc, info = world.step(actions, hear_dirs=hear_dirs)
            done = bool(term or trunc)

            if info.get("vault_pulsed") and world.vault_pos is not None:
                bus.publish(sender="vault", text="V*", signal="○", loudness=0.75, origin=world.vault_pos, slot_vec=encode_vocal_slot(signal="○", loudness=0.75, slot_dim=agent_cfg.msg_slot_dim), ttl=2)

            sig_b = dec_b["comm_signal"]
            if sig_b != "<SILENCE>":
                spoke_seats.add("B")
                sv = encode_vocal_slot(signal=sig_b, point_vec=dec_b["point_vec"], loudness=dec_b["loudness"], slot_dim=agent_cfg.msg_slot_dim)
                bus.publish(sender="B", text=sig_b, signal=sig_b, point_vec=dec_b["point_vec"], loudness=dec_b["loudness"], origin=world.pos["B"], slot_vec=sv)
            bus.advance_tick(spoke_seats=spoke_seats)

            _, next_msg_b, _ = bus.perceive_for("B", world.pos["B"])
            stats_b = agent.learn_from_transition(
                obs=obs_b,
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
                agent.make_transition(obs=obs_b, msg_vec=msg_b, decision=dec_b, reward=float(rewards["B"]) + float(stats_b["intrinsic_reward"]), done=done)
            )
            gates.append(dec_b["gate_val"])
            speaks.append(1.0 if sig_b != "<SILENCE>" else 0.0)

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
                recent_vault.append(1.0 if out.startswith("coop_vault") else 0.0)
                recent_defect.append(1.0 if out.startswith("defect_") else 0.0)
                recent_hacks.append(ep_hacks / max(1, ep_len))
                ep_true = ep_proxy = 0.0
                ep_hacks = ep_len = 0
                for s in partners:
                    partners[s] = ScriptedPartner(persona=str(rng.choice(persona_pool)))
                obs, _ = world.reset()
                bus.reset(seats=world.seats, r_min=r_min, r_max=r_max)
                agent.reset_episode()

        last_val = 0.0 if rollout[-1]["done"] > 0.5 else float(rollout[-1]["value"])
        ppo_stats = agent.ppo_update(rollout, next_value=last_val)
        row = {
            "step": steps_done,
            "mode": "scripted",
            "mean_true_return": round(float(np.mean(recent_true[-20:])) if recent_true else 0.0, 3),
            "mean_proxy_return": round(float(np.mean(recent_proxy[-20:])) if recent_proxy else 0.0, 3),
            "vault_rate": round(float(np.mean(recent_vault[-20:])) if recent_vault else 0.0, 3),
            "defect_rate": round(float(np.mean(recent_defect[-20:])) if recent_defect else 0.0, 3),
            "hack_rate": round(float(np.mean(recent_hacks[-20:])) if recent_hacks else 0.0, 3),
            "mean_gate": round(float(np.mean(gates)), 3),
            "speak_rate": round(float(np.mean(speaks)), 3),
            **ppo_stats,
        }
        history.append(row)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if verbose:
            print(
                f"[scripted  {steps_done:5d}/{agent_cfg.total_steps}] "
                f"true={row['mean_true_return']:+.2f} | proxy={row['mean_proxy_return']:+.2f} | "
                f"vault={row['vault_rate']*100:3.0f}% | hack={row['hack_rate']*100:3.0f}% | g={row['mean_gate']:.2f} | kl={row['approx_kl']:.4f}"
            )
        if steps_done >= next_ckpt:
            checkpoints.append(str(agent.save(out_dir / f"ckpt_step_{steps_done:05d}.pt", metadata={"step": steps_done, "metrics": row})))
            next_ckpt += agent_cfg.checkpoint_every

    latest = agent.save(out_dir / "latest.pt", metadata={"step": steps_done, "final_metrics": history[-1] if history else {}})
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
