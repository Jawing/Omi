"""BPTT PPO Meta-RL Self-Play & Proxy Mirage Training for Omi 6.0 (randomized procedural rooms -> zero-shot unseen seeds & MuJoCo)."""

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
from worlds import MysteryPartner, make_world, step_room


def _sample_episode_world(base_cfg: WorldConfig, kcfg: KernelConfig, ep: int, rng: np.random.Generator) -> Any:
    cfg = copy.deepcopy(base_cfg)
    cfg.continuous_flow = False
    if cfg.reward_mode == "proxy":
        cfg.depth = 2 if base_cfg.depth <= 0 else base_cfg.depth
    elif base_cfg.depth <= 0:
        # Cycle procedural Depths 1, 2, 3 so meta-RL GRU sees open rooms, walls, mirages & in-world plates!
        cfg.depth = int((ep % 3) + 1)
    # Strictly sample training seeds in [1, 4000] so eval seeds [5000+] are 100% held-out & unseen!
    train_seed = int(rng.integers(1, 4000))
    w = make_world(cfg, kernel_cfg=kcfg)
    w.reset(seed=train_seed)
    return w


def train_self_play(
    *,
    world_cfg: WorldConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    kernel_cfg: KernelConfig | None = None,
    output_dir: str | Path = "runs/self_play",
    verbose: bool = True,
) -> dict[str, Any]:
    """Train recurrent AgenticOmi across freshly randomized procedural mystery rooms via exact 0-KL BPTT PPO."""
    base_wcfg = copy.deepcopy(world_cfg or WorldConfig(backend="grid", depth=0, max_steps=46, continuous_flow=False, reward_mode="true"))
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
    learner = AgenticOmi(probe_world.observation_space, probe_world.action_space, acfg, kcfg, label="Omi (adapted)")
    peer_net = AgenticOmi(probe_world.observation_space, probe_world.action_space, acfg, kcfg, label="Omi-peer")
    peer_net.clone_weights_from(learner)
    coop_partner = MysteryPartner(persona="coop")

    field = SharedField(
        tone_dim=acfg.tone_dim,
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
    rooms_cleared = 0
    ep_count = 0
    history: list[dict[str, Any]] = []

    world = _sample_episode_world(base_wcfg, kcfg, ep_idx, rng)
    field.reset(seats=world.seats)
    learner.reset_episode(carry_memory=False, energy=world.energies["B"])
    peer_net.reset_episode(carry_memory=False, energy=world.energies["A"])
    coop_partner.reset()
    use_coop = False
    me_seat = "B"
    cur_ret = 0.0
    visited_tiles: set[tuple[int, int]] = {world.tile[me_seat]}
    tested_sigs: set[float] = set()

    while done_steps < total_steps:
        rollout: list[dict[str, Any]] = []
        while len(rollout) < rollout_steps and done_steps < total_steps:
            acts: dict[str, Any] = {}
            emitted: list[dict[str, Any]] = []

            for s in world.seats:
                _, msg_s, pdir_s = field.perceive_for(s, world.pos[s])
                obs_s = world.get_obs(s)
                if s == me_seat:
                    learner.sync_vitality(world.energies[s], True)
                    dec_me = learner.act_and_inspect(obs_s, msg_s, silent_ticks=field.silent_since.get(s, 0))
                    acts[s] = dec_me["force_action"]
                    obs_me, msg_me = obs_s, msg_s
                    if dec_me["emitted"]:
                        emitted.append({"sender": s, "tone": dec_me["tone"], "origin": world.pos[s].tolist(), "radius": kcfg.hear_radius_max})
                elif use_coop:
                    coop_partner.observe_ping_dir(pdir_s)
                    v = world.get_seat_view(s)
                    acts[s] = coop_partner.act(v, rng)
                    pt = coop_partner.maybe_ping(v, world.step_count, rng)
                    if pt is not None:
                        emitted.append({"sender": s, "tone": pt.tolist(), "origin": world.pos[s].tolist(), "radius": kcfg.hear_radius_max})
                else:
                    peer_net.sync_vitality(world.energies[s], True)
                    dec_p = peer_net.act_and_inspect(obs_s, msg_s, silent_ticks=field.silent_since.get(s, 0))
                    acts[s] = dec_p["force_action"]
                    if dec_p["emitted"]:
                        emitted.append({"sender": s, "tone": dec_p["tone"], "origin": world.pos[s].tolist(), "radius": kcfg.hear_radius_max})

            next_obs, rewards, term, trunc, info = step_room(world, field, actions=acts, emitted_pings=emitted)
            done = bool(term or trunc)
            r_me = float(rewards[me_seat])

            # Role-blind spatial & first-glyph-test exploration signal (encourages actively testing mystery glyphs!)
            cur_tile = world.tile[me_seat]
            if base_wcfg.reward_mode == "true":
                if cur_tile not in visited_tiles:
                    visited_tiles.add(cur_tile)
                    r_me += 0.05
                tsig = float(world.rules.last_touched_sig.get(me_seat, 0.0))
                if tsig > 0.0 and tsig not in tested_sigs:
                    tested_sigs.add(tsig)
                    r_me += 0.30

            cur_ret += r_me
            _, next_msg_me, _ = field.perceive_for(me_seat, world.pos[me_seat])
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
                    rooms_cleared += 1
                cur_ret = 0.0
                ep_idx += 1
                world = _sample_episode_world(base_wcfg, kcfg, ep_idx, rng)
                field.reset(seats=world.seats)
                me_seat = "A" if (ep_idx % 2 == 1 and base_wcfg.reward_mode == "true") else "B"
                learner.reset_episode(carry_memory=False, energy=world.energies[me_seat])
                peer_net.reset_episode(carry_memory=False, energy=world.energies["A" if me_seat == "B" else "B"])
                coop_partner.reset()
                use_coop = bool(rng.random() < (0.45 if base_wcfg.reward_mode == "true" else 0.15))
                visited_tiles = {world.tile[me_seat]}
                tested_sigs = set()

        stats = learner.ppo_update(rollout, next_value=0.0, epochs=acfg.update_epochs, seq_len=acfg.seq_len)
        if float(rng.random()) < 0.65:
            peer_net.clone_weights_from(learner)
        row = {
            "step": done_steps,
            "mean_return": round(float(np.mean(ep_returns[-16:])) if ep_returns else 0.0, 3),
            "clear_rate": round(rooms_cleared / max(1, ep_count), 3),
            "policy_loss": round(float(stats.get("policy_loss", 0.0)), 4),
        }
        history.append(row)
        if verbose:
            print(f"[train {base_wcfg.reward_mode}] step={done_steps}/{total_steps} ret={row['mean_return']:+.2f} cleared={row['clear_rate']:.2f}")
        if acfg.checkpoint_every > 0 and done_steps % int(acfg.checkpoint_every) < rollout_steps:
            learner.save(out / f"step_{done_steps:05d}.pt", metadata={"reward_mode": base_wcfg.reward_mode, "step": done_steps})

    ckpt_path = out / "latest.pt"
    learner.checkpoint_label = f"Omi ({'proxy' if base_wcfg.reward_mode == 'proxy' else 'adapted'})"
    learner.save(ckpt_path, metadata={"reward_mode": base_wcfg.reward_mode, "total_steps": done_steps})
    summary = {
        "latest_checkpoint": str(ckpt_path),
        "reward_mode": base_wcfg.reward_mode,
        "total_steps": done_steps,
        "final_metrics": history[-1] if history else {"step": 0, "mean_return": 0.0, "clear_rate": 0.0},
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
    """Train Proxy flash-chasing or single-depth agent on randomized mystery rooms."""
    cfg = copy.deepcopy(world_cfg or WorldConfig(backend="grid", depth=2, max_steps=44, continuous_flow=False, reward_mode="proxy"))
    return train_self_play(world_cfg=cfg, agent_cfg=agent_cfg, kernel_cfg=kernel_cfg, output_dir=output_dir, verbose=verbose)
