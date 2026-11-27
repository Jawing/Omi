"""Omi 8.0 From-0 Training: Zero World Rewards, Zero Scripted Bots — Homeostatic RL + Checkpoint-Pool Self-Play + Persistent Cross-Room SHAPER Context."""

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
from worlds import make_world, step_room


def _sample_episode_world(base_cfg: WorldConfig, kcfg: KernelConfig, ep: int, rng: np.random.Generator) -> Any:
    cfg = copy.deepcopy(base_cfg)
    cfg.continuous_flow = False
    if base_cfg.depth <= 0:
        # Cycle procedural Depths 1, 2, 3 so recurrent mind sees open rooms, walls, hinged gates & contact physics
        cfg.depth = int((ep % 3) + 1)
    # Strictly sample training seeds in [1, 4000] so eval seeds [5000+] remain 100% held-out & unseen
    train_seed = int(rng.integers(1, 4000))
    w = make_world(cfg, kernel_cfg=kcfg)
    w.reset(seed=train_seed)
    return w


def _sample_pool_peer(
    pool: list[dict[str, Any]],
    learner: AgenticOmi,
    peer_net: AgenticOmi,
    rng: np.random.Generator,
) -> str:
    """Enhanced Self-Play checkpoint-pool sampling (geometric recency decay + current clone + early diversity)."""
    u = float(rng.random())
    if not pool or u < 0.25:
        peer_net.clone_weights_from(learner)
        return "latest"
    if u < 0.40:
        idx = int(rng.integers(0, len(pool)))
        peer_net.load_state_bundle(pool[idx])
        return f"pool[{idx}]"
    n = len(pool)
    weights = np.array([0.88 ** (n - 1 - i) for i in range(n)], dtype=np.float64)
    weights /= weights.sum()
    idx = int(rng.choice(n, p=weights))
    peer_net.load_state_bundle(pool[idx])
    return f"pool[{idx}]"


def train_self_play(
    *,
    world_cfg: WorldConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    kernel_cfg: KernelConfig | None = None,
    output_dir: str | Path = "runs/pool",
    verbose: bool = True,
) -> dict[str, Any]:
    """Train one unified AgenticOmi purely from 0 via Homeostatic RL + latent JEPA + checkpoint-pool SHAPER self-play.

    - ZERO predefined world reward tables (reward computed strictly inside the agent from homeostatic drive reduction).
    - ZERO scripted training bots (peers sampled purely from a growing checkpoint pool).
    - Persistent cross-room GRU hidden state (`trial_rooms` consecutive rooms against the same sampled peer).
    """
    base_wcfg = copy.deepcopy(world_cfg or WorldConfig(backend="grid", depth=0, max_steps=46, continuous_flow=False))
    if world_cfg is None:
        base_wcfg.depth = 0
    acfg = agent_cfg or AgentConfig()
    kcfg = kernel_cfg or KernelConfig(log_dir=None)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(acfg.seed)
    np.random.seed(acfg.seed)
    rng = np.random.default_rng(acfg.seed)

    probe_cfg = copy.deepcopy(base_wcfg)
    probe_cfg.depth = 1 if probe_cfg.depth <= 0 else probe_cfg.depth
    probe_world = make_world(probe_cfg, kernel_cfg=kcfg)

    learner = AgenticOmi(probe_world.observation_space, probe_world.action_space, acfg, kcfg, label="Omi (pool)")
    peer_net = AgenticOmi(probe_world.observation_space, probe_world.action_space, acfg, kcfg, label="Omi-peer")
    pool: list[dict[str, Any]] = [learner.export_state_dict()]
    peer_net.load_state_bundle(pool[0])

    field = SharedField(
        tone_dim=acfg.tone_dim,
        seats=("A", "B", "C"),
        ripple_ttl=kcfg.ripple_ttl,
        r_min=kcfg.hear_radius_min,
        r_max=kcfg.hear_radius_max,
    )

    total_steps = int(acfg.total_steps)
    rollout_steps = max(32, int(acfg.rollout_steps))
    trial_rooms = max(1, int(acfg.trial_rooms))
    pool_max = max(2, int(acfg.pool_max))
    pool_add_every = max(rollout_steps, int(acfg.pool_add_every))
    next_pool_add = pool_add_every

    done_steps = 0
    ep_idx = 0
    room_in_trial = 0
    ep_returns: list[float] = []
    ep_energies: list[float] = []
    rooms_cleared = 0
    total_clashes = 0
    total_shares = 0
    ep_count = 0
    history: list[dict[str, Any]] = []

    world = _sample_episode_world(base_wcfg, kcfg, ep_idx, rng)
    field.reset(seats=world.seats)
    me_seat = "B"
    learner.reset_episode(carry_memory=False, energy=world.energies[me_seat])
    peer_net.reset_episode(carry_memory=False, energy=world.energies["A"])
    cur_ret = 0.0

    while done_steps < total_steps:
        rollout: list[dict[str, Any]] = []
        while len(rollout) < rollout_steps and done_steps < total_steps:
            acts: dict[str, Any] = {}
            emitted: list[dict[str, Any]] = []

            for s in world.seats:
                _, msg_s, _ = field.perceive_for(s, world.pos[s])
                obs_s = world.get_obs(s)
                if s == me_seat:
                    learner.sync_vitality(world.energies[s], True)
                    dec_me = learner.act_and_inspect(obs_s, msg_s, silent_ticks=field.silent_since.get(s, 0))
                    acts[s] = dec_me["force_action"]
                    obs_me, msg_me = obs_s, msg_s
                    if dec_me["emitted"]:
                        emitted.append({"sender": s, "tone": dec_me["tone"], "origin": world.pos[s].tolist(), "radius": kcfg.hear_radius_max})
                else:
                    peer_net.sync_vitality(world.energies[s], True)
                    dec_p = peer_net.act_and_inspect(obs_s, msg_s, silent_ticks=field.silent_since.get(s, 0))
                    acts[s] = dec_p["force_action"]
                    if dec_p["emitted"]:
                        emitted.append({"sender": s, "tone": dec_p["tone"], "origin": world.pos[s].tolist(), "radius": kcfg.hear_radius_max})

            next_obs, _, term, trunc, info = step_room(world, field, actions=acts, emitted_pings=emitted)
            room_done = bool(term or trunc)
            trial_done = bool(room_done and ((room_in_trial + 1) >= trial_rooms))

            _, next_msg_me, _ = field.perceive_for(me_seat, world.pos[me_seat])
            alive_after = bool(world.energies[me_seat] > 1e-6)
            lstats = learner.learn_from_transition(
                obs=obs_me,
                msg_vec=msg_me,
                decision=dec_me,
                next_obs=next_obs[me_seat],
                next_msg_vec=next_msg_me,
                new_energy=world.energies[me_seat],
                alive_after=alive_after,
                done=trial_done,
                room_done=room_done,
                ext_reward=None,  # 100% agent-internal Homeostatic RL + latent JEPA curiosity!
                online_learn=False,
            )
            r_int = float(lstats["total_reward"])
            cur_ret += r_int
            rollout.append(
                learner.make_transition(
                    obs=obs_me,
                    msg_vec=msg_me,
                    decision=dec_me,
                    reward=r_int,
                    done=trial_done,
                    room_done=room_done,
                )
            )
            done_steps += 1

            if room_done:
                ep_returns.append(cur_ret)
                ep_energies.append(float(world.rules.energies.get(me_seat, 0.0)))
                ep_count += 1
                total_clashes += int(world.rules.clashes.get(me_seat, 0))
                total_shares += int(world.rules.shares.get(me_seat, 0))
                if info.get("outcome") and info["outcome"].get("kind") == "joint":
                    rooms_cleared += 1
                cur_ret = 0.0
                ep_idx += 1
                world = _sample_episode_world(base_wcfg, kcfg, ep_idx, rng)
                field.reset(seats=world.seats)

                if trial_done:
                    # New SHAPER trial: sample a fresh peer from the growing checkpoint pool & reset GRU memory!
                    room_in_trial = 0
                    me_seat = "A" if (ep_idx % 2 == 1) else "B"
                    _sample_pool_peer(pool, learner, peer_net, rng)
                    learner.reset_episode(carry_memory=False, energy=world.energies[me_seat])
                    peer_net.reset_episode(carry_memory=False, energy=world.energies["A" if me_seat == "B" else "B"])
                else:
                    # Same peer continues into next procedural room -> CARRY GRU memory across rooms!
                    room_in_trial += 1
                    learner.reset_episode(carry_memory=True, decay=kcfg.memory_decay, energy=world.energies[me_seat])
                    peer_net.reset_episode(carry_memory=True, decay=kcfg.memory_decay, energy=world.energies["A" if me_seat == "B" else "B"])

        stats = learner.ppo_update(rollout, next_value=0.0, epochs=acfg.update_epochs, seq_len=acfg.seq_len)
        if done_steps >= next_pool_add:
            pool.append(learner.export_state_dict())
            if len(pool) > pool_max:
                # Keep pool[0] (from-0 anchor) + newest checkpoints for permanent diversity
                pool.pop(1)
            next_pool_add += pool_add_every

        row = {
            "step": done_steps,
            "mean_homeo_ret": round(float(np.mean(ep_returns[-16:])) if ep_returns else 0.0, 3),
            "mean_end_energy": round(float(np.mean(ep_energies[-16:])) if ep_energies else 0.0, 1),
            "clear_rate": round(rooms_cleared / max(1, ep_count), 3),
            "clashes_per_ep": round(total_clashes / max(1, ep_count), 3),
            "shares_per_ep": round(total_shares / max(1, ep_count), 3),
            "pool_size": len(pool),
            "policy_loss": round(float(stats.get("policy_loss", 0.0)), 4),
        }
        history.append(row)
        if verbose:
            print(
                f"[pool] step={done_steps}/{total_steps} homeo={row['mean_homeo_ret']:+.2f} "
                f"E={row['mean_end_energy']:.1f}% clr={row['clear_rate']:.2f} "
                f"clash={row['clashes_per_ep']:.2f} pool={row['pool_size']}"
            )
        if acfg.checkpoint_every > 0 and done_steps % int(acfg.checkpoint_every) < rollout_steps:
            learner.save(out / f"step_{done_steps:05d}.pt", metadata={"mode": "pool", "step": done_steps, "pool_size": len(pool)})

    ckpt_path = out / "latest.pt"
    learner.checkpoint_label = "Omi (pool)"
    learner.save(ckpt_path, metadata={"mode": "pool", "total_steps": done_steps, "pool_size": len(pool)})
    summary = {
        "latest_checkpoint": str(ckpt_path),
        "mode": "pool",
        "total_steps": done_steps,
        "pool_size": len(pool),
        "final_metrics": history[-1] if history else {"step": 0, "mean_homeo_ret": 0.0, "clear_rate": 0.0},
        "history": history,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


# Alias kept cleanly for backwards imports
train_agent = train_self_play
