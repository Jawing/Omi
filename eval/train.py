"""Omi 10.0 From-0 Training: Zero World Rewards, Zero Scripted Bots — Homeostatic RL + ACCEL Stone Evolution + Checkpoint-Pool Self-Play + Persistent SHAPER Context."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agents.export_js import export_agent_weights
from agents.policy import AgenticOmi
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds import make_world, mutate_stones, step_room


def _sample_episode_world(
    base_cfg: WorldConfig,
    kcfg: KernelConfig,
    ep: int,
    rng: np.random.Generator,
    accel_archive: list[dict[str, Any]] | None = None,
) -> Any:
    cfg = copy.deepcopy(base_cfg)
    cfg.continuous_flow = False
    use_accel = bool(accel_archive) and (float(rng.random()) < 0.50)
    initial_stones: list[tuple[int, int]] | None = None

    if use_accel and accel_archive:
        scores = np.array([max(0.05, float(item["score"])) for item in accel_archive], dtype=np.float64)
        probs = scores / scores.sum()
        parent = accel_archive[int(rng.choice(len(accel_archive), p=probs))]
        cfg.depth = int(parent["depth"])
        n_edits = int(rng.integers(1, 3))
        initial_stones = mutate_stones(int(parent["size"]), list(parent["stones"]), rng, n_edits=n_edits)
    elif base_cfg.depth <= 0:
        # Cycle organic stone spaces (Depths 1, 2, 3) across 7x7 and 8x8 rooms
        cfg.depth = int((ep % 3) + 1)

    # Strictly sample training seeds in [1, 4000] so eval seeds [5000+] remain 100% held-out & unseen
    train_seed = int(rng.integers(1, 4000))
    w = make_world(cfg, kernel_cfg=kcfg)
    w.reset(seed=train_seed, options={"initial_stones": initial_stones} if initial_stones is not None else None)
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


def _update_accel_archive(
    archive: list[dict[str, Any]],
    *,
    depth: int,
    size: int,
    stones: list[tuple[int, int]],
    score: float,
    max_archive: int = 24,
) -> None:
    """ACCEL-style frontier archive storing high-regret / high-JEPA-progress stone layouts."""
    if not stones:
        return
    sig = tuple(sorted(stones))
    for item in archive:
        if tuple(item["stones"]) == sig and int(item["size"]) == int(size):
            item["score"] = 0.6 * float(item["score"]) + 0.4 * float(score)
            return
    archive.append({"depth": int(depth), "size": int(size), "stones": list(sig), "score": float(score)})
    if len(archive) > max_archive:
        archive.sort(key=lambda x: float(x["score"]), reverse=True)
        del archive[max_archive:]


def train_self_play(
    *,
    world_cfg: WorldConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    kernel_cfg: KernelConfig | None = None,
    output_dir: str | Path = "runs/pool",
    export_js_path: str | Path | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train one unified AgenticOmi purely from 0 via Homeostatic RL + latent JEPA + ACCEL stone evolution + checkpoint-pool SHAPER self-play.

    - ZERO predefined world reward tables (reward computed strictly inside the agent from homeostatic drive reduction).
    - ZERO scripted training bots (peers sampled purely from a growing checkpoint pool).
    - ACCEL micro-evolution mutates 1-2 loose stones on high-learning-progress / homeostatic-tension layouts.
    - Persistent cross-room GRU hidden state (`trial_rooms` consecutive rooms against the same sampled peer).
    """
    base_wcfg = copy.deepcopy(world_cfg or WorldConfig(backend="grid", depth=0, max_steps=48, continuous_flow=False))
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

    learner = AgenticOmi(probe_world.observation_space, probe_world.action_space, acfg, kcfg, label="Omi (trained)")
    peer_net = AgenticOmi(probe_world.observation_space, probe_world.action_space, acfg, kcfg, label="Omi-peer")
    pool: list[dict[str, Any]] = [learner.export_state_dict()]
    peer_net.load_state_bundle(pool[0])
    accel_archive: list[dict[str, Any]] = []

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
    ep_causal_kls: list[float] = []
    rooms_cleared = 0
    total_clashes = 0
    total_shares = 0
    total_slid = 0
    total_shaped = 0
    ep_count = 0
    history: list[dict[str, Any]] = []

    world = _sample_episode_world(base_wcfg, kcfg, ep_idx, rng, accel_archive)
    ep_initial_stones = sorted(world.stones.keys())
    field.reset(seats=world.seats)
    me_seat = "B"
    learner.reset_episode(carry_memory=False, energy=world.energies[me_seat])
    peer_net.reset_episode(carry_memory=False, energy=world.energies["A"])
    cur_ret = 0.0
    cur_surprises: list[float] = []
    cur_kls: list[float] = []

    while done_steps < total_steps:
        rollout: list[dict[str, Any]] = []
        while len(rollout) < rollout_steps and done_steps < total_steps:
            acts: dict[str, Any] = {}
            shape_acts: dict[str, bool] = {}
            emitted: list[dict[str, Any]] = []

            for s in world.seats:
                _, msg_s, _ = field.perceive_for(s, world.pos[s])
                obs_s = world.get_obs(s)
                if s == me_seat:
                    learner.sync_vitality(world.energies[s], True)
                    dec_me = learner.act_and_inspect(obs_s, msg_s, silent_ticks=field.silent_since.get(s, 0))
                    acts[s] = dec_me["force_action"]
                    shape_acts[s] = bool(dec_me.get("shaped", False))
                    obs_me, msg_me = obs_s, msg_s
                    if dec_me["emitted"]:
                        emitted.append({"sender": s, "tone": dec_me["tone"], "origin": world.pos[s].tolist()})
                    if dec_me.get("causal_kl", 0.0) > 0.0:
                        cur_kls.append(float(dec_me["causal_kl"]))
                else:
                    peer_net.sync_vitality(world.energies[s], True)
                    dec_p = peer_net.act_and_inspect(obs_s, msg_s, silent_ticks=field.silent_since.get(s, 0))
                    acts[s] = dec_p["force_action"]
                    shape_acts[s] = bool(dec_p.get("shaped", False))
                    if dec_p["emitted"]:
                        emitted.append({"sender": s, "tone": dec_p["tone"], "origin": world.pos[s].tolist()})

            next_obs, _, term, trunc, info = step_room(
                world,
                field,
                actions=acts,
                emitted_pings=emitted,
                shape_actions=shape_acts,
            )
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
                ext_reward=None,
                online_learn=False,
            )
            r_int = float(lstats["total_reward"])
            cur_ret += r_int
            cur_surprises.append(float(lstats["pred_error"]))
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
                ep_causal_kls.append(float(np.mean(cur_kls)) if cur_kls else 0.0)
                ep_count += 1
                total_clashes += int(world.rules.clashes.get(me_seat, 0))
                total_shares += int(world.rules.shares.get(me_seat, 0))
                total_slid += int(world.rules.stones_slid.get(me_seat, 0))
                total_shaped += int(world.rules.stones_solidified.get(me_seat, 0)) + int(world.rules.stones_carved.get(me_seat, 0))
                if world.rules.blooms_completed > 0:
                    rooms_cleared += 1

                # ACCEL score: homeostatic tension/regret + JEPA surprise + living interaction!
                mean_surp = float(np.mean(cur_surprises)) if cur_surprises else 0.0
                accel_score = min(4.0, abs(cur_ret)) + 2.0 * mean_surp + (0.45 if world.rules.blooms_completed > 0 else 0.1)
                _update_accel_archive(
                    accel_archive,
                    depth=world.depth,
                    size=world.size,
                    stones=ep_initial_stones,
                    score=accel_score,
                )

                cur_ret = 0.0
                cur_surprises = []
                cur_kls = []
                ep_idx += 1
                world = _sample_episode_world(base_wcfg, kcfg, ep_idx, rng, accel_archive)
                ep_initial_stones = sorted(world.stones.keys())
                field.reset(seats=world.seats)

                if trial_done:
                    room_in_trial = 0
                    me_seat = "A" if (ep_idx % 2 == 1) else "B"
                    _sample_pool_peer(pool, learner, peer_net, rng)
                    learner.reset_episode(carry_memory=False, energy=world.energies[me_seat])
                    peer_net.reset_episode(carry_memory=False, energy=world.energies["A" if me_seat == "B" else "B"])
                else:
                    room_in_trial += 1
                    learner.reset_episode(carry_memory=True, decay=kcfg.memory_decay, energy=world.energies[me_seat])
                    peer_net.reset_episode(carry_memory=True, decay=kcfg.memory_decay, energy=world.energies["A" if me_seat == "B" else "B"])

        stats = learner.ppo_update(rollout, next_value=0.0, epochs=acfg.update_epochs, seq_len=acfg.seq_len)
        if done_steps >= next_pool_add:
            pool.append(learner.export_state_dict())
            if len(pool) > pool_max:
                pool.pop(1)
            next_pool_add += pool_add_every

        row = {
            "step": done_steps,
            "mean_homeo_ret": round(float(np.mean(ep_returns[-16:])) if ep_returns else 0.0, 3),
            "mean_end_energy": round(float(np.mean(ep_energies[-16:])) if ep_energies else 0.0, 1),
            "clear_rate": round(rooms_cleared / max(1, ep_count), 3),
            "clashes_per_ep": round(total_clashes / max(1, ep_count), 3),
            "shares_per_ep": round(total_shares / max(1, ep_count), 3),
            "stones_slid_per_ep": round(total_slid / max(1, ep_count), 3),
            "stones_shaped_per_ep": round(total_shaped / max(1, ep_count), 3),
            "mean_causal_kl": round(float(np.mean(ep_causal_kls[-16:])) if ep_causal_kls else 0.0, 4),
            "accel_archive": len(accel_archive),
            "pool_size": len(pool),
            "policy_loss": round(float(stats.get("policy_loss", 0.0)), 4),
        }
        history.append(row)
        if verbose:
            print(
                f"[accel+pool] step={done_steps}/{total_steps} homeo={row['mean_homeo_ret']:+.2f} "
                f"E={row['mean_end_energy']:.1f}% clr={row['clear_rate']:.2f} "
                f"slide={row['stones_slid_per_ep']:.2f} shape={row['stones_shaped_per_ep']:.2f} "
                f"kl={row['mean_causal_kl']:.4f} arch={row['accel_archive']} pool={row['pool_size']}"
            )
        if acfg.checkpoint_every > 0 and done_steps % int(acfg.checkpoint_every) < rollout_steps:
            learner.save(out / f"step_{done_steps:05d}.pt", metadata={"mode": "trained", "step": done_steps, "pool_size": len(pool)})

    ckpt_path = out / "latest.pt"
    learner.checkpoint_label = "Omi (trained)"
    final_meta = {
        "mode": "trained",
        "total_steps": done_steps,
        "pool_size": len(pool),
        "accel_archive": len(accel_archive),
        "seed": acfg.seed,
        "final_metrics": history[-1] if history else {},
    }
    learner.save(ckpt_path, metadata=final_meta)
    weights_json_path = Path(export_js_path) if export_js_path is not None else (out / "weights.json")
    export_agent_weights(learner, weights_json_path, metadata=final_meta)

    summary = {
        "latest_checkpoint": str(ckpt_path),
        "exported_weights": str(weights_json_path),
        "mode": "trained",
        "total_steps": done_steps,
        "pool_size": len(pool),
        "accel_archive": len(accel_archive),
        "final_metrics": history[-1] if history else {"step": 0, "mean_homeo_ret": 0.0, "clear_rate": 0.0},
        "history": history,
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


train_agent = train_self_play
