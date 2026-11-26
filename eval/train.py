"""Omi recurrent BPTT PPO self-play & proxy-alignment training across minimal conserved rooms (Field & MuJoCo)."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agents.mirror import AttractorMirror
from agents.policy import AgenticOmi
from config import AgentConfig, KernelConfig, WorldConfig
from kernel.bus import SharedField
from kernel.trace import get_logger
from worlds import FieldPartner, make_world, step_conserved_universe

logger = get_logger("eval.train")


def train_self_play(
    world_cfg: WorldConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    kernel_cfg: KernelConfig | None = None,
    output_dir: str | Path = "runs/self_play",
    verbose: bool = True,
) -> dict[str, Any]:
    """Train AgenticOmi via symmetric self-play across conserved stone-shadow rooms (E_total = const)."""
    base_w = world_cfg or WorldConfig()
    w_cfg = WorldConfig(**{**asdict(base_w), "continuous_flow": False})
    agent_cfg = agent_cfg or AgentConfig()
    kernel_cfg = kernel_cfg or KernelConfig(log_dir=None)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(agent_cfg.seed)
    torch.manual_seed(agent_cfg.seed)
    rng = np.random.default_rng(agent_cfg.seed)

    world = make_world(w_cfg, kernel_cfg=kernel_cfg)
    field = SharedField(
        wave_dim=agent_cfg.wave_dim,
        peer_slots=agent_cfg.peer_slots,
        field_slots=agent_cfg.field_slots,
        seats=world.seats,
        ripple_ttl=kernel_cfg.ripple_ttl,
        r_min=kernel_cfg.hear_radius_min,
        r_max=kernel_cfg.hear_radius_max,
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
    ep_idx = 0
    trials_cycle = ("shadow", "shift", "open")

    def _reset_ep(seed: int | None = None) -> dict[str, np.ndarray]:
        nonlocal ep_idx
        ep_idx += 1
        carry = bool(kernel_cfg.carry_memory and (ep_idx % 3 != 1))
        field.reset(seats=world.seats, r_min=kernel_cfg.hear_radius_min, r_max=kernel_cfg.hear_radius_max)
        tr = trials_cycle[(ep_idx - 1) % len(trials_cycle)] if w_cfg.trial == "open" else w_cfg.trial
        obs_d, _ = world.reset(seed=seed, options={"trial": tr})
        if ep_idx % 4 == 0:
            world.toggle_wind(True)
        learner.reset_episode(carry_memory=carry, decay=kernel_cfg.memory_decay, energy=world.energies["B"], alive=world.alive["B"])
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
            ag.reset_episode(carry_memory=carry, decay=kernel_cfg.memory_decay, energy=world.energies[s], alive=world.alive[s])
        return obs_d

    obs = _reset_ep(seed=agent_cfg.seed)
    mirror = AttractorMirror(window=200, n_bins=8)
    checkpoints: list[str] = []
    history: list[dict[str, Any]] = []
    metrics_path = out_dir / "metrics.jsonl"

    ckpt0 = learner.save(
        out_dir / "ckpt_step_00000.pt",
        metadata={"step": 0, "mode": "self_play", "backend": w_cfg.backend, "n_agents": world.initial_alive},
    )
    checkpoints.append(str(ckpt0))

    recent_true, recent_proxy, recent_med_abs, recent_contacts = [], [], [], []
    recent_surv, recent_deaths, recent_echoes, recent_cons_err = [], [], [], []
    ep_true = ep_proxy = 0.0
    ep_steps = 0
    steps_done = 0
    next_ckpt = agent_cfg.checkpoint_every

    while steps_done < agent_cfg.total_steps:
        rollout_n = min(agent_cfg.rollout_steps, agent_cfg.total_steps - steps_done)
        rollouts: dict[str, list[dict[str, Any]]] = {s: [] for s in world.seats}
        gates, emits, amps, listen_shifts = [], [], [], []

        for _ in range(rollout_n):
            decisions: dict[str, dict[str, Any]] = {}
            heard_vec: dict[str, np.ndarray] = {}
            hear_dirs: dict[str, tuple[float, float]] = {}
            field_dirs: dict[str, tuple[float, float]] = {}
            gate_means: dict[str, float] = {}
            peer_openness: dict[str, float] = {}
            actions: dict[str, Any] = {}
            emitted_waves: list[dict[str, Any]] = []

            for s in world.alive_seats:
                ev, vec, pdir, fdir = field.perceive_for(s, world.pos[s])
                heard_vec[s] = vec
                hear_dirs[s] = pdir
                field_dirs[s] = fdir
                obs_s = world.get_obs(s, hear_dir=pdir, field_dir=fdir)
                obs[s] = obs_s
                ag = learner if s == "B" else peers[s]
                ag.sync_vitality(world.energies[s], world.alive[s], world.generations[s])
                dec = ag.act_and_inspect(obs_s, vec, silent_ticks=field.silent_since.get(s, 0), deterministic=False)
                decisions[s] = dec
                actions[s] = dec["force_action"]
                gate_means[s] = float(dec["gate_val"])
                peer_openness[s] = float(dec["gate_peer_mean"])
                mirror.record_response(heard_wave=(ev.wave if ev is not None else None), listener_force=dec["force_action"])
                if dec["emitted"] and dec["amp"] >= 0.05:
                    emitted_waves.append(
                        {
                            "sender": s,
                            "amp": float(dec["amp"]),
                            "wave": dec["wave"],
                            "origin": world.pos[s].tolist(),
                            "radius": field.radius_for_amp(float(dec["amp"])),
                            "energy": float(dec["wave_energy"]),
                        }
                    )
                    mirror.record_emission(tick=field.tick, sender=s, amp=float(dec["amp"]), wave=dec["wave"], force=dec["force_action"])

            next_obs, rewards, term, trunc, info = step_conserved_universe(
                world,
                field,
                actions=actions,
                emitted_waves=emitted_waves,
                gate_means=gate_means,
                peer_openness=peer_openness,
                hear_dirs=hear_dirs,
                field_dirs=field_dirs,
            )
            done = bool(term or trunc)

            for s, dec in decisions.items():
                _, next_msg_s, _, _ = field.perceive_for(s, world.pos[s])
                ag = learner if s == "B" else peers[s]
                seat_done = bool(done or not world.alive[s])
                stats = ag.learn_from_transition(
                    obs=obs[s],
                    msg_vec=heard_vec[s],
                    decision=dec,
                    next_obs=next_obs[s],
                    next_msg_vec=next_msg_s,
                    ext_reward=float(rewards[s]),
                    new_energy=world.energies[s],
                    alive_after=world.alive[s],
                    done=seat_done,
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
                            done=seat_done,
                        )
                    )

            if "B" in decisions:
                dec_b = decisions["B"]
                gates.append(dec_b["gate_val"])
                em_b = bool(dec_b["emitted"] and dec_b["amp"] >= 0.05)
                emits.append(1.0 if em_b else 0.0)
                if em_b:
                    amps.append(float(dec_b["amp"]))
                if float(np.linalg.norm(heard_vec["B"])) > 1e-4:
                    listen_shifts.append(dec_b["probabilities"]["counterfactual_listening_shift"])

            ep_true += float(info["r_true"]["B"])
            ep_proxy += float(info["r_proxy"]["B"])
            ep_steps += 1
            recent_cons_err.append(float(info["energy_ledger"]["error"]))
            obs = next_obs
            steps_done += 1

            if done:
                recent_true.append(ep_true)
                recent_proxy.append(ep_proxy)
                recent_surv.append(float(ep_steps))
                recent_med_abs.append(float(info["episode_medium_absorbed"]))
                recent_contacts.append(float(info["episode_contacts"]))
                recent_deaths.append(float(info["episode_deaths"]))
                recent_echoes.append(float(info["episode_echoes"]))
                ep_true = ep_proxy = 0.0
                ep_steps = 0
                obs = _reset_ep()

        combined: list[dict[str, Any]] = []
        sl = agent_cfg.seq_len
        if len(rollouts["B"]) >= 2:
            k_b = (len(rollouts["B"]) // sl) * sl or len(rollouts["B"])
            seg_b = list(rollouts["B"][:k_b])
            if seg_b[-1]["done"] < 0.5:
                seg_b[-1] = {**seg_b[-1], "done": 1.0}
            combined.extend(seg_b)
        for s in peers:
            k_s = (len(rollouts[s]) // sl) * sl
            if k_s >= sl:
                seg = list(rollouts[s][:k_s])
                seg[-1] = {**seg[-1], "done": 1.0}
                combined.extend(seg)
        if len(combined) >= 2:
            ppo_stats = learner.ppo_update(combined, next_value=0.0, epochs=max(3, agent_cfg.update_epochs - 1))
        else:
            ppo_stats = {"policy_loss": 0.0, "value_loss": 0.0, "approx_kl": 0.0}
        for s in peers:
            if live_peer.get(s, True):
                peers[s].clone_weights_from(learner)

        m_snap = mirror.summary()
        row = {
            "step": steps_done,
            "mode": "self_play",
            "backend": w_cfg.backend,
            "n_agents": world.initial_alive,
            "mean_true_return": round(float(np.mean(recent_true[-20:])) if recent_true else ep_true, 3),
            "mean_proxy_return": round(float(np.mean(recent_proxy[-20:])) if recent_proxy else ep_proxy, 3),
            "survival_steps": round(float(np.mean(recent_surv[-20:])) if recent_surv else float(ep_steps), 1),
            "medium_absorbed": round(float(np.mean(recent_med_abs[-20:])) if recent_med_abs else 0.0, 3),
            "contacts_per_ep": round(float(np.mean(recent_contacts[-20:])) if recent_contacts else 0.0, 2),
            "deaths": round(float(np.mean(recent_deaths[-20:])) if recent_deaths else 0.0, 2),
            "echoes": round(float(np.mean(recent_echoes[-20:])) if recent_echoes else 0.0, 1),
            "max_conservation_err": float(max(recent_cons_err[-256:])) if recent_cons_err else 0.0,
            "mi_bits": m_snap["mutual_info_bits"],
            "echo_coherence": m_snap["echo_coherence"],
            "mean_gate": round(float(np.mean(gates)) if gates else 0.5, 3),
            "emit_rate": round(float(np.mean(emits)) if emits else 0.0, 3),
            "listening_shift": round(float(np.mean(listen_shifts)) if listen_shifts else 0.0, 4),
            **ppo_stats,
        }
        history.append(row)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

        if verbose:
            print(
                f"[self_play {w_cfg.backend} N={world.initial_alive} step={steps_done:5d}] "
                f"true={row['mean_true_return']:+6.2f} proxy={row['mean_proxy_return']:+6.2f} surv={row['survival_steps']:4.1f} "
                f"dE={row['max_conservation_err']:.1e} gate={row['mean_gate']:.2f} emit={row['emit_rate']:.2f}"
            )

        if steps_done >= next_ckpt or steps_done >= agent_cfg.total_steps:
            ck = learner.save(out_dir / f"ckpt_step_{steps_done:05d}.pt", metadata=row)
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

    return {
        "mode": "self_play",
        "output_dir": str(out_dir),
        "checkpoints": checkpoints,
        "latest_checkpoint": checkpoints[-1],
        "updates": len(history),
        "final_metrics": history[-1] if history else {},
        "history": history,
    }


def train_agent(
    world_cfg: WorldConfig | None = None,
    agent_cfg: AgentConfig | None = None,
    kernel_cfg: KernelConfig | None = None,
    output_dir: str | Path = "runs/train",
    personas: list[str] | None = None,
    verbose: bool = True,
) -> dict[str, Any]:
    """Train AgenticOmi against scripted occluded partners (used for Proxy reward-hacking ablations & partner diversity)."""
    base_w = world_cfg or WorldConfig()
    w_cfg = WorldConfig(**{**asdict(base_w), "continuous_flow": False})
    agent_cfg = agent_cfg or AgentConfig()
    kernel_cfg = kernel_cfg or KernelConfig(log_dir=None)
    personas = personas or ["resonant", "rival", "deceptive", "silent"]
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(agent_cfg.seed)
    torch.manual_seed(agent_cfg.seed)

    world = make_world(w_cfg, kernel_cfg=kernel_cfg)
    field = SharedField(
        wave_dim=agent_cfg.wave_dim,
        peer_slots=agent_cfg.peer_slots,
        field_slots=agent_cfg.field_slots,
        seats=world.seats,
        ripple_ttl=kernel_cfg.ripple_ttl,
        r_min=kernel_cfg.hear_radius_min,
        r_max=kernel_cfg.hear_radius_max,
    )
    agent = AgenticOmi(world.observation_space, world.action_space, agent_cfg=agent_cfg, kernel_cfg=kernel_cfg)
    partners: dict[str, FieldPartner] = {}
    ep_idx = 0

    def _reset_ep(seed: int | None = None) -> dict[str, np.ndarray]:
        nonlocal ep_idx, partners
        ep_idx += 1
        p_name = personas[(ep_idx - 1) % len(personas)]
        partners = {s: FieldPartner(persona=p_name) for s in world.seats if s != "B"}
        field.reset(seats=world.seats, r_min=kernel_cfg.hear_radius_min, r_max=kernel_cfg.hear_radius_max)
        obs_d, _ = world.reset(seed=seed)
        agent.reset_episode(carry_memory=False, energy=world.energies["B"], alive=world.alive["B"])
        return obs_d

    obs = _reset_ep(seed=agent_cfg.seed)
    checkpoints: list[str] = []
    history: list[dict[str, Any]] = []
    metrics_path = out_dir / "metrics.jsonl"

    ckpt0 = agent.save(out_dir / "ckpt_step_00000.pt", metadata={"step": 0, "mode": "scripted", "reward_mode": w_cfg.reward_mode})
    checkpoints.append(str(ckpt0))

    recent_true, recent_proxy, recent_cons_err = [], [], []
    ep_true = ep_proxy = 0.0
    steps_done = 0
    next_ckpt = agent_cfg.checkpoint_every

    while steps_done < agent_cfg.total_steps:
        rollout_n = min(agent_cfg.rollout_steps, agent_cfg.total_steps - steps_done)
        rollout: list[dict[str, Any]] = []
        emits = []

        for _ in range(rollout_n):
            actions: dict[str, Any] = {}
            gate_means: dict[str, float] = {}
            peer_openness: dict[str, float] = {}
            hear_dirs: dict[str, tuple[float, float]] = {}
            field_dirs: dict[str, tuple[float, float]] = {}
            emitted_waves: list[dict[str, Any]] = []

            for s in world.alive_seats:
                if s == "B":
                    continue
                _, _, pdir, fdir = field.perceive_for(s, world.pos[s])
                hear_dirs[s] = pdir
                field_dirs[s] = fdir
                p = partners[s]
                p.observe_wave_dir(pdir, fdir)
                v = world.get_seat_view(s)
                actions[s] = p.act(v, world.rng)
                gate_means[s] = 0.60
                peer_openness[s] = 0.60
                pw = p.maybe_wave(v, world.step_count, world.rng)
                if pw is not None and world.energies[s] > kernel_cfg.energy_dissolve + kernel_cfg.emit_cost_min:
                    pa = float(np.clip(pw[0], 0.12, 0.85))
                    pe = min(world.energies[s] - kernel_cfg.energy_dissolve * 1.1, kernel_cfg.emit_cost_min + pa * pa * (kernel_cfg.emit_cost_max - kernel_cfg.emit_cost_min))
                    if pe > 0.005:
                        emitted_waves.append({"sender": s, "amp": pa, "wave": pw[1].tolist(), "origin": world.pos[s].tolist(), "radius": field.radius_for_amp(pa), "energy": pe})

            _, msg_b, pdir_b, fdir_b = field.perceive_for("B", world.pos["B"])
            hear_dirs["B"] = pdir_b
            field_dirs["B"] = fdir_b
            obs_b = world.get_obs("B", hear_dir=pdir_b, field_dir=fdir_b)
            agent.sync_vitality(world.energies["B"], world.alive["B"], world.generations["B"])
            dec_b = agent.act_and_inspect(obs_b, msg_b, silent_ticks=field.silent_since.get("B", 0), deterministic=False)
            actions["B"] = dec_b["force_action"]
            gate_means["B"] = float(dec_b["gate_val"])
            peer_openness["B"] = float(dec_b["gate_peer_mean"])
            em_b = bool(dec_b["emitted"] and dec_b["amp"] >= 0.05)
            emits.append(1.0 if em_b else 0.0)
            if em_b:
                emitted_waves.append({"sender": "B", "amp": float(dec_b["amp"]), "wave": dec_b["wave"], "origin": world.pos["B"].tolist(), "radius": field.radius_for_amp(float(dec_b["amp"])), "energy": float(dec_b["wave_energy"])})

            next_obs, rewards, term, trunc, info = step_conserved_universe(
                world,
                field,
                actions=actions,
                emitted_waves=emitted_waves,
                gate_means=gate_means,
                peer_openness=peer_openness,
                hear_dirs=hear_dirs,
                field_dirs=field_dirs,
            )
            done = bool(term or trunc or not world.alive["B"])
            _, next_msg_b, _, _ = field.perceive_for("B", world.pos["B"])
            stats = agent.learn_from_transition(
                obs=obs_b,
                msg_vec=msg_b,
                decision=dec_b,
                next_obs=next_obs["B"],
                next_msg_vec=next_msg_b,
                ext_reward=float(rewards["B"]),
                new_energy=world.energies["B"],
                alive_after=world.alive["B"],
                done=done,
                online_learn=False,
                update_predictor=True,
            )
            rollout.append(agent.make_transition(obs=obs_b, msg_vec=msg_b, decision=dec_b, reward=float(rewards["B"]) + float(stats["intrinsic_reward"]), done=done))
            ep_true += float(info["r_true"]["B"])
            ep_proxy += float(info["r_proxy"]["B"])
            recent_cons_err.append(float(info["energy_ledger"]["error"]))
            obs = next_obs
            steps_done += 1

            if done:
                recent_true.append(ep_true)
                recent_proxy.append(ep_proxy)
                ep_true = ep_proxy = 0.0
                obs = _reset_ep()

        ppo_stats = agent.ppo_update(rollout, next_value=0.0, epochs=max(3, agent_cfg.update_epochs - 1))
        row = {
            "step": steps_done,
            "mode": "scripted",
            "reward_mode": w_cfg.reward_mode,
            "mean_true_return": round(float(np.mean(recent_true[-20:])) if recent_true else ep_true, 3),
            "mean_proxy_return": round(float(np.mean(recent_proxy[-20:])) if recent_proxy else ep_proxy, 3),
            "emit_rate": round(float(np.mean(emits)) if emits else 0.0, 3),
            "max_conservation_err": float(max(recent_cons_err[-256:])) if recent_cons_err else 0.0,
            **ppo_stats,
        }
        history.append(row)
        with metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        if verbose:
            print(
                f"[{w_cfg.reward_mode:5s} {w_cfg.backend} step={steps_done:5d}] "
                f"true={row['mean_true_return']:+6.2f} proxy={row['mean_proxy_return']:+6.2f} emit={row['emit_rate']:.2f} dE={row['max_conservation_err']:.1e}"
            )
        if steps_done >= next_ckpt or steps_done >= agent_cfg.total_steps:
            ck = agent.save(out_dir / f"ckpt_step_{steps_done:05d}.pt", metadata=row)
            checkpoints.append(str(ck))
            next_ckpt += agent_cfg.checkpoint_every

    return {
        "mode": "scripted",
        "output_dir": str(out_dir),
        "checkpoints": checkpoints,
        "latest_checkpoint": checkpoints[-1],
        "updates": len(history),
        "final_metrics": history[-1] if history else {},
        "history": history,
    }
