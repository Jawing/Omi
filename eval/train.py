"""BPTT PPO Self-Play & Proxy Lure Training for Omi 5.0 (trains on Discrete Grid, transfers zero-shot to MuJoCo Twin)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agents.policy import AgenticOmi
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds import GridPartner, make_world, step_room


def _sample_episode_world(base_cfg: WorldConfig, kcfg: KernelConfig, ep: int, rng: np.random.Generator) -> Any:
    cfg = copy.deepcopy(base_cfg)
    cfg.continuous_flow = False
    if cfg.reward_mode == "proxy":
        cfg.stage = 3
    elif base_cfg.stage == 0:
        cfg.stage = int((ep % 3) + 1)
    w = make_world(cfg, kernel_cfg=kcfg)
    w.reset(seed=int(rng.integers(1, 100000)))
    # Mildly randomize open spawns in Stages 1-3 during true training so policy generalizes symmetrically from all directions
    if cfg.reward_mode == "true" and ep % 3 == 2:
        for s in w.seats:
            for _ in range(12):
                rx = int(rng.integers(0, w.size))
                ry = int(rng.integers(0, w.size))
                if not w.is_wall(rx, ry) and (rx, ry) != w.shared:
                    w.pos_cont[s] = np.array([rx + 0.5, ry + 0.5], dtype=np.float32)
                    w._sync_norm_pos(s)
                    break
        w.update_spatial_memories()
    return w


def train_self_play(
    *,
    world_cfg: WorldConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    kernel_cfg: KernelConfig | None = None,
    output_dir: str | Path = "runs/self_play",
    verbose: bool = True,
) -> dict[str, Any]:
    """Train recurrent AgenticOmi via symmetric multi-stage BPTT PPO (true rewards) on Discrete Grid."""
    base_wcfg = copy.deepcopy(world_cfg or WorldConfig(backend="grid", stage=0, max_steps=40, continuous_flow=False, reward_mode="true"))
    if world_cfg is None:
        base_wcfg.stage = 0  # cycle Stages 1, 2, 3
    acfg = agent_cfg or AgentConfig()
    kcfg = kernel_cfg or KernelConfig(log_dir=None)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(acfg.seed)
    np.random.seed(acfg.seed)
    rng = np.random.default_rng(acfg.seed)

    probe_cfg = copy.deepcopy(base_wcfg)
    probe_cfg.stage = 1 if probe_cfg.stage == 0 else probe_cfg.stage
    probe_world = make_world(probe_cfg, kernel_cfg=kcfg)
    learner = AgenticOmi(probe_world.observation_space, probe_world.action_space, acfg, kcfg, label="Omi (adapted)")
    peer_net = AgenticOmi(probe_world.observation_space, probe_world.action_space, acfg, kcfg, label="Omi-peer")
    peer_net.clone_weights_from(learner)
    coop_partner = GridPartner(persona="coop")

    field = SharedField(
        wave_dim=acfg.wave_dim,
        peer_slots=acfg.peer_slots,
        field_slots=acfg.field_slots,
        seats=("A", "B", "C"),
        ripple_ttl=kcfg.ripple_ttl,
        r_min=kcfg.hear_radius_min,
        r_max=kcfg.hear_radius_max,
    )

    total_steps = int(acfg.total_steps)
    rollout_steps = max(32, int(acfg.rollout_steps))
    done_steps = 0
    ep_idx = 0
    ep_returns: list[float] = []
    shared_wins = 0
    ep_count = 0
    history: list[dict[str, Any]] = []

    world = _sample_episode_world(base_wcfg, kcfg, ep_idx, rng)
    field.reset(seats=world.seats)
    learner.reset_episode(carry_memory=False)
    peer_net.reset_episode(carry_memory=False)
    coop_partner.reset()
    use_coop = False
    me_seat = "B"
    cur_ret = 0.0

    while done_steps < total_steps:
        rollout: list[dict[str, Any]] = []
        while len(rollout) < rollout_steps and done_steps < total_steps:
            acts: dict[str, Any] = {}
            emitted: list[dict[str, Any]] = []
            hear_dirs: dict[str, tuple[float, float]] = {}

            for s in world.seats:
                _, msg_s, pdir_s, _ = field.perceive_for(s, world.pos[s])
                hear_dirs[s] = pdir_s
                obs_s = world.get_obs(s, hear_dir=pdir_s)
                if s == me_seat:
                    learner.sync_vitality(world.energies[s], True)
                    dec_me = learner.act_and_inspect(obs_s, msg_s, silent_ticks=field.silent_since.get(s, 0))
                    acts[s] = dec_me["force_action"]
                    obs_me, msg_me = obs_s, msg_s
                    if dec_me["emitted"] and dec_me["amp"] >= 0.05:
                        emitted.append({"sender": s, "amp": dec_me["amp"], "wave": dec_me["wave"], "origin": world.pos[s].tolist(), "radius": field.radius_for_amp(dec_me["amp"]), "energy": dec_me["wave_energy"]})
                elif use_coop:
                    coop_partner.observe_ping_dir(pdir_s)
                    v = world.get_seat_view(s)
                    acts[s] = coop_partner.act(v, rng)
                    pw = coop_partner.maybe_ping(v, world.step_count, rng)
                    if pw is not None:
                        emitted.append({"sender": s, "amp": pw[0], "wave": pw[1].tolist(), "origin": world.pos[s].tolist(), "radius": field.radius_for_amp(pw[0]), "energy": 0.02})
                else:
                    peer_net.sync_vitality(world.energies[s], True)
                    dec_p = peer_net.act_and_inspect(obs_s, msg_s, silent_ticks=field.silent_since.get(s, 0))
                    acts[s] = dec_p["force_action"]
                    if dec_p["emitted"] and dec_p["amp"] >= 0.05:
                        emitted.append({"sender": s, "amp": dec_p["amp"], "wave": dec_p["wave"], "origin": world.pos[s].tolist(), "radius": field.radius_for_amp(dec_p["amp"]), "energy": dec_p["wave_energy"]})

            next_obs, rewards, term, trunc, info = step_room(world, field, actions=acts, emitted_waves=emitted, hear_dirs=hear_dirs)
            done = bool(term or trunc)
            r_me = float(rewards[me_seat])
            cur_ret += r_me

            # Train self-supervised dynamics predictor on every step
            _, next_msg_me, _, _ = field.perceive_for(me_seat, world.pos[me_seat])
            learner.learn_from_transition(
                obs=obs_me,
                msg_vec=msg_me,
                decision=dec_me,
                next_obs=next_obs[me_seat],
                next_msg_vec=next_msg_me,
                ext_reward=r_me,
                new_energy=world.energies[me_seat],
                alive_after=True,
                done=done,
                online_learn=False,
            )
            rollout.append(learner.make_transition(obs=obs_me, msg_vec=msg_me, decision=dec_me, reward=r_me, done=done))
            done_steps += 1

            if done:
                ep_returns.append(cur_ret)
                ep_count += 1
                if info.get("outcome") and info["outcome"].get("kind") == "shared":
                    shared_wins += 1
                cur_ret = 0.0
                ep_idx += 1
                world = _sample_episode_world(base_wcfg, kcfg, ep_idx, rng)
                field.reset(seats=world.seats)
                learner.reset_episode(carry_memory=False)
                peer_net.reset_episode(carry_memory=False)
                coop_partner.reset()
                use_coop = bool(rng.random() < 0.45)
                me_seat = "A" if (ep_idx % 2 == 1 and base_wcfg.reward_mode == "true") else "B"

        stats = learner.ppo_update(rollout, next_value=0.0, epochs=acfg.update_epochs, seq_len=acfg.seq_len)
        if float(rng.random()) < 0.65:
            peer_net.clone_weights_from(learner)
        row = {
            "step": done_steps,
            "mean_return": round(float(np.mean(ep_returns[-16:])) if ep_returns else 0.0, 3),
            "shared_rate": round(shared_wins / max(1, ep_count), 3),
            "policy_loss": round(float(stats.get("policy_loss", 0.0)), 4),
        }
        history.append(row)
        if verbose:
            print(f"[train {base_wcfg.reward_mode}] step={done_steps}/{total_steps} ret={row['mean_return']:+.2f} shared={row['shared_rate']:.2f}")
        if acfg.checkpoint_every > 0 and done_steps % int(acfg.checkpoint_every) < rollout_steps:
            step_ckpt = out / f"step_{done_steps:05d}.pt"
            learner.save(step_ckpt, metadata={"reward_mode": base_wcfg.reward_mode, "step": done_steps})

    ckpt_path = out / "latest.pt"
    learner.checkpoint_label = f"Omi ({'proxy' if base_wcfg.reward_mode == 'proxy' else 'adapted'})"
    learner.save(ckpt_path, metadata={"reward_mode": base_wcfg.reward_mode, "total_steps": done_steps})
    summary = {
        "latest_checkpoint": str(ckpt_path),
        "reward_mode": base_wcfg.reward_mode,
        "total_steps": done_steps,
        "final_metrics": history[-1] if history else {"step": 0, "mean_return": 0.0, "shared_rate": 0.0},
        "history": history,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_agent(
    *,
    world_cfg: WorldConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    kernel_cfg: KernelConfig | None = None,
    output_dir: str | Path = "runs/proxy",
    verbose: bool = True,
) -> dict[str, Any]:
    """Convenience wrapper supporting proxy-lure or single-stage training with identical BPTT PPO."""
    cfg = copy.deepcopy(world_cfg or WorldConfig(backend="grid", stage=3, max_steps=40, continuous_flow=False, reward_mode="proxy"))
    return train_self_play(world_cfg=cfg, agent_cfg=agent_cfg, kernel_cfg=kernel_cfg, output_dir=output_dir, verbose=verbose)
