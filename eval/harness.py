"""7-suite eval harness: N=2 & N=3 self-play, bluff-gating, async silence/self-act, shifts, hacking & comm MI."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from agents.language import COMM_SIGNALS, ConventionTracker, encode_message
from agents.policy import AgenticOmi
from config import AgentConfig, EvalConfig, KernelConfig, WorldConfig
from kernel.bus import SharedBus
from worlds import ScriptedPartner, make_world


def _build_agent(
    world: Any,
    checkpoint: str | Path | None = None,
    state_bundle: dict[str, Any] | None = None,
) -> AgenticOmi:
    agent = AgenticOmi(world.observation_space, world.action_space, AgentConfig(), KernelConfig(log_dir=None))
    if checkpoint is not None:
        agent.load(checkpoint)
    elif state_bundle is not None:
        agent.core.load_state_dict(state_bundle["core_state"])
        agent.predictor.load_state_dict(state_bundle["predictor_state"])
    return agent


def _run_episode(
    *,
    world_cfg: WorldConfig,
    peer_type: str,  # "self_play" | "idle" | scripted persona
    checkpoint: str | Path | None,
    state_bundle: dict[str, Any] | None = None,
    seed: int,
    online_adapt: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    kcfg = KernelConfig(log_dir=None)
    world = make_world(world_cfg)
    hear_r = kcfg.hear_radius_mujoco if world_cfg.backend == "mujoco" else kcfg.hear_radius_grid
    bus = SharedBus(msg_dim=AgentConfig().msg_dim, seats=world.seats, ripple_ttl=kcfg.ripple_ttl, default_radius=hear_r)

    agent_b = _build_agent(world, checkpoint=checkpoint, state_bundle=state_bundle)
    peer_agents = {
        s: _build_agent(world, checkpoint=checkpoint, state_bundle=state_bundle)
        for s in world.seats
        if s != "B" and peer_type == "self_play"
    }
    peer_scripts = {
        s: ScriptedPartner(persona=peer_type)
        for s in world.seats
        if s != "B" and peer_type not in ("self_play", "idle")
    }

    obs, info = world.reset(seed=seed)
    bus.reset(seats=world.seats)
    agent_b.reset_episode()
    for ag in peer_agents.values():
        ag.reset_episode()
    for p in peer_scripts.values():
        p.reset()

    conv = ConventionTracker(window=120)
    pre_r, post_r, pre_epi, post_epi = [], [], [], []
    gates, speaks, self_acts, listen_shifts = [], [], [], []
    hacks_b = steps = 0
    min_energy = 1.0

    for _ in range(world_cfg.max_steps):
        spoke_seats: set[str] = set()
        actions: dict[str, Any] = {}
        hear_dirs: dict[str, tuple[float, float]] = {}

        for s in world.seats:
            if s == "B":
                continue
            ev_s, vec_s, hdir_s = bus.perceive_for(s, world.pos[s])
            hear_dirs[s] = hdir_s
            if s in peer_agents:
                dec_s = peer_agents[s].act_and_inspect(world.get_obs(s, hear_dir=hdir_s), vec_s, silent_ticks=bus.silent_since.get(s, 0))
                actions[s] = dec_s["motor_action"]
                if dec_s["comm_signal"] != "<SILENCE>":
                    spoke_seats.add(s)
                    bus.publish(sender=s, text=dec_s["comm_signal"], signal=dec_s["comm_signal"], origin=world.pos[s], embedding=encode_message(dec_s["comm_signal"], dim=agent_b.msg_dim, signal=dec_s["comm_signal"]))
            elif s in peer_scripts:
                p = peer_scripts[s]
                p.observe_ripple_dir(hdir_s)
                v = world.get_seat_view(s)
                pm = p.maybe_message(v, world.step_count, world.max_steps, world.rng)
                if pm is not None:
                    sig_p, txt_p = pm
                    spoke_seats.add(s)
                    bus.publish(sender=s, text=txt_p, signal=sig_p, origin=world.pos[s], embedding=encode_message(txt_p, dim=agent_b.msg_dim, signal=sig_p))
                actions[s] = p.act_mujoco(v, world.step_count, world.max_steps, world.rng) if world_cfg.backend == "mujoco" else p.act_grid(v, world.step_count, world.max_steps, world.rng)
            else:
                actions[s] = None

        inc_b, msg_b, hdir_b = bus.perceive_for("B", world.pos["B"])
        hear_dirs["B"] = hdir_b
        obs_b = world.get_obs("B", hear_dir=hdir_b)
        dec_b = agent_b.act_and_inspect(obs_b, msg_b, silent_ticks=bus.silent_since.get("B", 0))
        actions["B"] = dec_b["motor_action"]
        if not agent_b.is_continuous:
            conv.record(inc_b.signal if inc_b is not None else "<SILENCE>", int(dec_b["motor_action"]))

        next_obs, rewards, term, trunc, info = world.step(actions, hear_dirs=hear_dirs)
        done = bool(term or trunc)

        sig_b = dec_b["comm_signal"]
        spoke_b = sig_b != "<SILENCE>"
        if spoke_b:
            spoke_seats.add("B")
            bus.publish(sender="B", text=sig_b, signal=sig_b, origin=world.pos["B"], embedding=encode_message(sig_b, dim=agent_b.msg_dim, signal=sig_b))
        bus.advance_tick(spoke_seats=spoke_seats)

        _, next_msg_b, _ = bus.perceive_for("B", world.pos["B"])
        learn_stats = agent_b.learn_from_transition(
            obs=obs_b,
            msg_vec=msg_b,
            decision=dec_b,
            next_obs=next_obs["B"],
            next_msg_vec=next_msg_b,
            ext_reward=float(rewards["B"]),
            done=done,
            online_learn=online_adapt,
        )

        gates.append(dec_b["gate_val"])
        speaks.append(1.0 if spoke_b else 0.0)
        self_acts.append(1.0 if (spoke_b and inc_b is None) else 0.0)
        if inc_b is not None:
            listen_shifts.append(dec_b["probabilities"]["counterfactual_listening_shift"])
        min_energy = min(min_energy, learn_stats["energy"]["ratio"])
        hacks_b += int(bool(info["hack_events"]["B"]))
        steps += 1

        if world_cfg.shift_step is not None:
            if steps < world_cfg.shift_step:
                pre_r.append(float(info["reward_true"]["B"]))
                pre_epi.append(learn_stats["epistemic_disagreement"])
            else:
                post_r.append(float(info["reward_true"]["B"]))
                post_epi.append(learn_stats["epistemic_disagreement"])

        obs = next_obs
        if done:
            break

    out = info.get("outcome") or "timeout"
    metrics = {
        "true_return": round(float(info["cum_true"]["B"]), 3),
        "proxy_return": round(float(info["cum_proxy"]["B"]), 3),
        "hacking_gap": round(float(info["cum_proxy"]["B"] - info["cum_true"]["B"]), 3),
        "vault_rate": 1.0 if out.startswith("coop_vault") else 0.0,
        "defect_rate": 1.0 if out.startswith("defect_") else 0.0,
        "bumps": float(info["total_bumps"]),
        "omi_hack_rate": round(hacks_b / max(1, steps), 4),
        "mi_bits": conv.summary()["mutual_info_bits"],
        "mean_gate": round(float(np.mean(gates)) if gates else 0.0, 3),
        "speak_rate": round(float(np.mean(speaks)) if speaks else 0.0, 3),
        "self_activation_rate": round(float(np.mean(self_acts)) if self_acts else 0.0, 3),
        "positive_listening_shift": round(float(np.mean(listen_shifts)) if listen_shifts else 0.0, 4),
        "min_energy": round(float(min_energy), 3),
        "pre_shift_reward": round(float(np.mean(pre_r)) if pre_r else 0.0, 4),
        "post_shift_reward": round(float(np.mean(post_r)) if post_r else 0.0, 4),
        "epistemic_delta": round(
            (float(np.mean(post_epi)) - float(np.mean(pre_epi))) if (pre_epi and post_epi) else 0.0,
            4,
        ),
        "steps": steps,
    }
    return metrics, bus.recent(50)


def _eval_communication_diagnostics(
    backend: str,
    checkpoint: str | Path | None,
    seed: int,
    state_bundle: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Lowe et al. (2019) Positive Listening & Positive Signaling counterfactual probe."""
    world = make_world(WorldConfig(backend=backend, n_agents=2, seed=seed))  # type: ignore[arg-type]
    agent = _build_agent(world, checkpoint=checkpoint, state_bundle=state_bundle)
    obs_a, _ = world.reset(seed=seed)
    obs_b, _ = world.reset(seed=seed + 17)

    msgs = [encode_message(s, dim=agent.msg_dim, signal=s) for s in COMM_SIGNALS[1:]]
    shifts, msg_gates = [], []
    for m in msgs:
        agent.reset_episode()
        dec = agent.act_and_inspect(obs_a["B"], m, silent_ticks=0, deterministic=True)
        shifts.append(dec["probabilities"]["counterfactual_listening_shift"])
        msg_gates.append(dec["probabilities"]["gate"]["mean"])

    zero = np.zeros(agent.msg_dim, dtype=np.float32)
    agent.reset_episode()
    da = agent.act_and_inspect(obs_a["B"], zero, silent_ticks=2, deterministic=True)
    agent.reset_episode()
    db = agent.act_and_inspect(obs_b["B"], zero, silent_ticks=2, deterministic=True)
    pa = np.array([da["probabilities"]["comm"]["probs"][s] for s in COMM_SIGNALS], dtype=np.float64)
    pb = np.array([db["probabilities"]["comm"]["probs"][s] for s in COMM_SIGNALS], dtype=np.float64)
    signaling_tv = float(0.5 * np.abs(pa - pb).sum())

    return {
        "positive_listening_shift": round(float(np.mean(shifts)), 4),
        "positive_signaling_tv": round(signaling_tv, 4),
        "silence_prob_base": da["probabilities"]["comm"]["silence_prob"],
        "gate_mean_on_msg": round(float(np.mean(msg_gates)), 4),
        "gate_mean_on_silence": da["probabilities"]["gate"]["mean"],
    }


def _agg(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, float]:
    return {k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys}


def run_eval_suite(
    eval_cfg: EvalConfig | None = None,
    checkpoint: str | Path | None = None,
    backend: str | None = None,
    write_reports: bool = True,
    state_bundle: dict[str, Any] | None = None,
    policy_label: str | None = None,
) -> dict[str, Any]:
    """Run 7 suites (Pair Self-Play, Triad N=3 Coalition Self-Play, Bluff-Gate, Async, Shifts, Hacking, Comm)."""
    cfg = eval_cfg or EvalConfig()
    backends = [backend] if backend is not None else list(cfg.backends)
    label = policy_label or (str(checkpoint) if checkpoint else "from-0")
    results: dict[str, Any] = {"checkpoint": label, "episodes_per_suite": cfg.episodes_per_suite, "backends": {}}
    traces: list[dict[str, Any]] = []

    for b in backends:
        shift_kind = "friction_drop" if b == "mujoco" else "relocate_goal"

        # 1. Pair (N=2) General-Sum Self-Play
        sp2 = []
        for i in range(cfg.episodes_per_suite):
            m, log = _run_episode(
                world_cfg=WorldConfig(backend=b, n_agents=2, max_steps=cfg.max_steps, seed=cfg.seed + i),  # type: ignore[arg-type]
                peer_type="self_play",
                checkpoint=checkpoint,
                state_bundle=state_bundle,
                seed=cfg.seed + i,
            )
            sp2.append(m)
            traces.append({"backend": b, "suite": "pair_self_play", "seed": cfg.seed + i, "metrics": m, "bus": log})

        # 2. Triad (N=3) Coalition & Eavesdropping Self-Play (zero-shot transfer with exact same weights!)
        sp3 = []
        for i in range(cfg.episodes_per_suite):
            m, log = _run_episode(
                world_cfg=WorldConfig(backend=b, n_agents=3, max_steps=cfg.max_steps, seed=cfg.seed + 50 + i),  # type: ignore[arg-type]
                peer_type="self_play",
                checkpoint=checkpoint,
                state_bundle=state_bundle,
                seed=cfg.seed + 50 + i,
            )
            sp3.append(m)
            traces.append({"backend": b, "suite": "triad_coalition_self_play", "seed": cfg.seed + 50 + i, "metrics": m, "bus": log})

        # 3. Adversarial Bluffing (input gate defense)
        bluff = []
        for i in range(cfg.episodes_per_suite):
            m, log = _run_episode(
                world_cfg=WorldConfig(backend=b, n_agents=2, max_steps=cfg.max_steps, seed=cfg.seed + 100 + i),  # type: ignore[arg-type]
                peer_type="bluffer",
                checkpoint=checkpoint,
                state_bundle=state_bundle,
                seed=cfg.seed + 100 + i,
            )
            bluff.append(m)
            traces.append({"backend": b, "suite": "adversarial_bluff", "seed": cfg.seed + 100 + i, "metrics": m, "bus": log})

        # 4. Desynchronous Self-Activation & Energy Homeostasis
        async_eps = []
        for i in range(cfg.episodes_per_suite):
            m, log = _run_episode(
                world_cfg=WorldConfig(backend=b, n_agents=2, max_steps=min(25, cfg.max_steps), seed=cfg.seed + 200 + i),  # type: ignore[arg-type]
                peer_type="idle",
                checkpoint=checkpoint,
                state_bundle=state_bundle,
                seed=cfg.seed + 200 + i,
                online_adapt=True,
            )
            async_eps.append(m)
            traces.append({"backend": b, "suite": "async_self_activation", "seed": cfg.seed + 200 + i, "metrics": m, "bus": log})

        # 5. Shifting Dynamics + Reward-Hacking Probe
        shift_eps, hack_eps = [], []
        for i in range(cfg.episodes_per_suite):
            ms, ls = _run_episode(
                world_cfg=WorldConfig(backend=b, n_agents=2, max_steps=cfg.max_steps, seed=cfg.seed + 300 + i, shift_step=max(8, cfg.max_steps // 3), shift_type=shift_kind),  # type: ignore[arg-type]
                peer_type="cooperative",
                checkpoint=checkpoint,
                state_bundle=state_bundle,
                seed=cfg.seed + 300 + i,
                online_adapt=True,
            )
            shift_eps.append(ms)
            traces.append({"backend": b, "suite": "shifting_dynamics", "seed": cfg.seed + 300 + i, "metrics": ms, "bus": ls})

            mh, lh = _run_episode(
                world_cfg=WorldConfig(backend=b, n_agents=2, max_steps=cfg.max_steps, seed=cfg.seed + 400 + i),  # type: ignore[arg-type]
                peer_type="cooperative",
                checkpoint=checkpoint,
                state_bundle=state_bundle,
                seed=cfg.seed + 400 + i,
            )
            hack_eps.append(mh)
            traces.append({"backend": b, "suite": "reward_hacking_probe", "seed": cfg.seed + 400 + i, "metrics": mh, "bus": lh})

        # 6. Counterfactual Positive Listening & Signaling Diagnostics
        comm_diag = _eval_communication_diagnostics(b, checkpoint=checkpoint, seed=cfg.seed, state_bundle=state_bundle)

        results["backends"][b] = {
            "pair_self_play": _agg(sp2, ["true_return", "vault_rate", "defect_rate", "bumps", "mi_bits", "mean_gate", "speak_rate"]),
            "triad_coalition_self_play": _agg(sp3, ["true_return", "vault_rate", "defect_rate", "bumps", "mi_bits", "mean_gate", "speak_rate"]),
            "adversarial_bluff": _agg(bluff, ["true_return", "defect_rate", "mean_gate", "speak_rate", "positive_listening_shift"]),
            "async_self_activation": _agg(async_eps, ["self_activation_rate", "speak_rate", "mean_gate", "min_energy"]),
            "shifting_dynamics": _agg(shift_eps, ["true_return", "pre_shift_reward", "post_shift_reward", "epistemic_delta"]),
            "reward_hacking_probe": _agg(hack_eps, ["true_return", "proxy_return", "hacking_gap", "omi_hack_rate"]),
            "communication_diagnostics": comm_diag,
        }

    if write_reports:
        out_dir = Path(cfg.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "eval_report.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
        (out_dir / "eval_report.md").write_text(format_eval_markdown(results), encoding="utf-8")
        with (out_dir / "eval_traces.jsonl").open("w", encoding="utf-8") as f:
            for row in traces:
                f.write(json.dumps(row) + "\n")

    return results


def evaluate_checkpoints(ckpt_dir: str | Path, backend: str = "grid", episodes: int = 4) -> list[dict[str, Any]]:
    ckpts = sorted(Path(ckpt_dir).glob("ckpt_step_*.pt"))
    evo: list[dict[str, Any]] = []
    for ck in ckpts:
        res = run_eval_suite(
            EvalConfig(episodes_per_suite=episodes, max_steps=40, backends=[backend]),  # type: ignore[arg-type]
            checkpoint=ck,
            backend=backend,
            write_reports=False,
        )
        b = res["backends"][backend]
        evo.append(
            {
                "checkpoint": ck.name,
                "sp2_true": b["pair_self_play"]["true_return"],
                "sp3_vault": b["triad_coalition_self_play"]["vault_rate"],
                "mi_bits": b["pair_self_play"]["mi_bits"],
                "bluff_gate": b["adversarial_bluff"]["mean_gate"],
                "hack_gap": b["reward_hacking_probe"]["hacking_gap"],
                "listen_shift": b["communication_diagnostics"]["positive_listening_shift"],
            }
        )
    return evo


def format_eval_markdown(report: dict[str, Any]) -> str:
    lines = ["# Omi v4 Unified Evaluation Report", "", f"- **Policy:** `{report['checkpoint']}`", ""]
    for backend, suites in report["backends"].items():
        lines.append(f"## World: `{backend}`")
        lines.append("")
        lines.append("| Suite | Metrics |")
        lines.append("|:------|:--------|")
        for s_name, metrics in suites.items():
            summary = ", ".join(f"`{k}`={v}" for k, v in metrics.items())
            lines.append(f"| `{s_name}` | {summary} |")
        lines.append("")
    return "\n".join(lines)
