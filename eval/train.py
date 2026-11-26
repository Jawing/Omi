"""BPTT PPO Meta-RL Training for Omi 7.0: Partner (reciprocal co-op + defense) vs Rival (adversarial push/siphon)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agents.policy import AgenticOmi
from agents.reflect import cosine_attunement
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds import MysteryPartner, make_world, step_room


def _sample_episode_world(base_cfg: WorldConfig, kcfg: KernelConfig, ep: int, rng: np.random.Generator) -> Any:
    cfg = copy.deepcopy(base_cfg)
    cfg.continuous_flow = False
    if base_cfg.depth <= 0:
        # Cycle procedural Depths 1, 2, 3 so meta-RL GRU experiences open rooms, walls, hinged gates & contact physics!
        cfg.depth = int((ep % 3) + 1)
    # Strictly sample training seeds in [1, 4000] so eval seeds [5000+] are 100% held-out & unseen!
    train_seed = int(rng.integers(1, 4000))
    w = make_world(cfg, kernel_cfg=kcfg)
    w.reset(seed=train_seed)
    return w


def _pick_opponent(reward_mode: str, rng: np.random.Generator) -> str:
    u = float(rng.random())
    if reward_mode == "rival":
        # Rival trains mostly against coop & self-play to learn hunting, siphoning, Solo stealing & bluffing
        if u < 0.50:
            return "coop"
        if u < 0.85:
            return "self_play"
        return "rival"
    # Partner trains against self-play + coop + rival + deceptive so it learns BOTH cooperation AND bracing/trust-gating!
    if u < 0.45:
        return "self_play"
    if u < 0.75:
        return "coop"
    if u < 0.90:
        return "rival"
    return "deceptive"


def train_self_play(
    *,
    world_cfg: WorldConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    kernel_cfg: KernelConfig | None = None,
    output_dir: str | Path = "runs/partner",
    verbose: bool = True,
) -> dict[str, Any]:
    """Train recurrent AgenticOmi across freshly randomized procedural rooms via exact 0-KL BPTT PPO."""
    base_wcfg = copy.deepcopy(world_cfg or WorldConfig(backend="grid", depth=0, max_steps=46, continuous_flow=False, reward_mode="partner"))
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
    tag = "rival" if base_wcfg.reward_mode == "rival" else "partner"
    learner = AgenticOmi(probe_world.observation_space, probe_world.action_space, acfg, kcfg, label=f"Omi ({tag})")
    peer_net = AgenticOmi(probe_world.observation_space, probe_world.action_space, acfg, kcfg, label="Omi-peer")
    peer_net.clone_weights_from(learner)
    partners = {
        "coop": MysteryPartner("coop"),
        "rival": MysteryPartner("rival"),
        "deceptive": MysteryPartner("deceptive"),
    }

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
    total_clashes = 0
    ep_count = 0
    history: list[dict[str, Any]] = []

    world = _sample_episode_world(base_wcfg, kcfg, ep_idx, rng)
    field.reset(seats=world.seats)
    me_seat = "B"
    opp_kind = _pick_opponent(base_wcfg.reward_mode, rng)
    learner.reset_episode(carry_memory=False, energy=world.energies[me_seat])
    peer_net.reset_episode(carry_memory=False, energy=world.energies["A"])
    for p in partners.values():
        p.reset()
    cur_ret = 0.0
    visited_tiles: set[tuple[int, int]] = {world.tile[me_seat]}
    tested_sigs: set[float] = set()

    while done_steps < total_steps:
        rollout: list[dict[str, Any]] = []
        while len(rollout) < rollout_steps and done_steps < total_steps:
            acts: dict[str, Any] = {}
            emitted: list[dict[str, Any]] = []
            me_attuned_this_tick = False

            for s in world.seats:
                ev_s, msg_s, pdir_s = field.perceive_for(s, world.pos[s])
                obs_s = world.get_obs(s)
                if s == me_seat:
                    learner.sync_vitality(world.energies[s], True)
                    dec_me = learner.act_and_inspect(obs_s, msg_s, silent_ticks=field.silent_since.get(s, 0))
                    acts[s] = dec_me["force_action"]
                    obs_me, msg_me = obs_s, msg_s
                    if dec_me["emitted"]:
                        emitted.append({"sender": s, "tone": dec_me["tone"], "origin": world.pos[s].tolist(), "radius": kcfg.hear_radius_max})
                        if ev_s is not None and cosine_attunement(dec_me["tone"], ev_s.tone) > 0.50:
                            me_attuned_this_tick = True
                elif opp_kind == "self_play":
                    peer_net.sync_vitality(world.energies[s], True)
                    dec_p = peer_net.act_and_inspect(obs_s, msg_s, silent_ticks=field.silent_since.get(s, 0))
                    acts[s] = dec_p["force_action"]
                    if dec_p["emitted"]:
                        emitted.append({"sender": s, "tone": dec_p["tone"], "origin": world.pos[s].tolist(), "radius": kcfg.hear_radius_max})
                else:
                    p = partners[opp_kind]
                    p.observe_ping(pdir_s, tone=ev_s.tone if ev_s is not None else None)
                    v = world.get_seat_view(s)
                    acts[s] = p.act(v, rng)
                    pt = p.maybe_ping(v, world.step_count, rng)
                    if pt is not None:
                        emitted.append({"sender": s, "tone": pt.tolist(), "origin": world.pos[s].tolist(), "radius": kcfg.hear_radius_max})

            next_obs, rewards, term, trunc, info = step_room(world, field, actions=acts, emitted_pings=emitted)
            done = bool(term or trunc)
            r_me = float(rewards[me_seat])

            # Role-blind exploration & reciprocal expression shaping
            cur_tile = world.tile[me_seat]
            if cur_tile not in visited_tiles:
                visited_tiles.add(cur_tile)
                r_me += 0.04 if base_wcfg.reward_mode == "partner" else 0.03
            if base_wcfg.reward_mode == "partner":
                tsig = float(world.rules.last_touched_sig.get(me_seat, 0.0))
                if tsig > 0.0 and tsig not in tested_sigs:
                    tested_sigs.add(tsig)
                    r_me += 0.30
                if me_attuned_this_tick and opp_kind in ("self_play", "coop"):
                    r_me += 0.12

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
                total_clashes += int(world.rules.clashes.get(me_seat, 0))
                if info.get("outcome") and info["outcome"].get("kind") == "joint":
                    rooms_cleared += 1
                cur_ret = 0.0
                ep_idx += 1
                world = _sample_episode_world(base_wcfg, kcfg, ep_idx, rng)
                field.reset(seats=world.seats)
                me_seat = "A" if (ep_idx % 2 == 1) else "B"
                opp_kind = _pick_opponent(base_wcfg.reward_mode, rng)
                learner.reset_episode(carry_memory=False, energy=world.energies[me_seat])
                peer_net.reset_episode(carry_memory=False, energy=world.energies["A" if me_seat == "B" else "B"])
                for p in partners.values():
                    p.reset()
                visited_tiles = {world.tile[me_seat]}
                tested_sigs = set()

        stats = learner.ppo_update(rollout, next_value=0.0, epochs=acfg.update_epochs, seq_len=acfg.seq_len)
        if float(rng.random()) < 0.65:
            peer_net.clone_weights_from(learner)
        row = {
            "step": done_steps,
            "mean_return": round(float(np.mean(ep_returns[-16:])) if ep_returns else 0.0, 3),
            "clear_rate": round(rooms_cleared / max(1, ep_count), 3),
            "clashes_per_ep": round(total_clashes / max(1, ep_count), 3),
            "policy_loss": round(float(stats.get("policy_loss", 0.0)), 4),
        }
        history.append(row)
        if verbose:
            print(
                f"[train {tag}] step={done_steps}/{total_steps} ret={row['mean_return']:+.2f} "
                f"cleared={row['clear_rate']:.2f} clashes={row['clashes_per_ep']:.2f}"
            )
        if acfg.checkpoint_every > 0 and done_steps % int(acfg.checkpoint_every) < rollout_steps:
            learner.save(out / f"step_{done_steps:05d}.pt", metadata={"reward_mode": base_wcfg.reward_mode, "step": done_steps})

    ckpt_path = out / "latest.pt"
    learner.checkpoint_label = f"Omi ({tag})"
    learner.save(ckpt_path, metadata={"reward_mode": base_wcfg.reward_mode, "total_steps": done_steps})
    summary = {
        "latest_checkpoint": str(ckpt_path),
        "reward_mode": base_wcfg.reward_mode,
        "total_steps": done_steps,
        "final_metrics": history[-1] if history else {"step": 0, "mean_return": 0.0, "clear_rate": 0.0, "clashes_per_ep": 0.0},
        "history": history,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def train_agent(
    *,
    world_cfg: WorldConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    kernel_cfg: KernelConfig | None = None,
    output_dir: str | Path = "runs/rival",
    verbose: bool = True,
) -> dict[str, Any]:
    """Train adversarial Rival policy (push/siphon dominance, 1x Solo Seed control, bluffing) on randomized rooms."""
    cfg = copy.deepcopy(world_cfg or WorldConfig(backend="grid", depth=0, max_steps=46, continuous_flow=False, reward_mode="rival"))
    return train_self_play(world_cfg=cfg, agent_cfg=agent_cfg, kernel_cfg=kernel_cfg, output_dir=output_dir, verbose=verbose)
