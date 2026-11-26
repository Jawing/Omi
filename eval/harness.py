"""Zero-shot unseen-seed generalization evaluation for Omi 6.0 across Discrete Grid & Continuous MuJoCo Twin."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from agents.policy import AgenticOmi
from config import AgentConfig, EvalConfig, KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds import MysteryPartner, make_world, step_room


def _build_agent(
    world: Any,
    acfg: AgentConfig,
    kcfg: KernelConfig,
    *,
    checkpoint: str | Path | None = None,
    state_bundle: dict[str, Any] | None = None,
    label: str = "from-0",
) -> AgenticOmi:
    ag = AgenticOmi(world.observation_space, world.action_space, acfg, kcfg, label=label)
    if checkpoint is not None:
        ag.load(checkpoint)
    elif state_bundle is not None:
        ag.core.load_state_dict(state_bundle["core_state"])
        ag.predictor.load_state_dict(state_bundle["predictor_state"])
    return ag


def _run_episode(
    *,
    backend: str,
    depth: int,
    max_steps: int,
    seed: int,
    partner_mode: str,  # "self_play" | "coop" | "deceptive"
    checkpoint: str | Path | None = None,
    state_bundle: dict[str, Any] | None = None,
    policy_label: str = "from-0",
) -> dict[str, float]:
    kcfg = KernelConfig(log_dir=None)
    acfg = AgentConfig()
    wcfg = WorldConfig(
        backend=backend,  # type: ignore[arg-type]
        depth=depth,
        max_steps=max_steps,
        continuous_flow=False,
        reward_mode="true",
        seed=seed,
    )
    world = make_world(wcfg, kernel_cfg=kcfg)
    field = SharedField(
        tone_dim=acfg.tone_dim,
        seats=world.seats,
        ripple_ttl=kcfg.ripple_ttl,
        r_min=kcfg.hear_radius_min,
        r_max=kcfg.hear_radius_max,
    )
    world.reset(seed=seed)
    field.reset(seats=world.seats)
    rng = np.random.default_rng(seed + 101)

    agents: dict[str, AgenticOmi] = {}
    partners: dict[str, MysteryPartner] = {}
    for s in world.seats:
        if s == "B" or partner_mode == "self_play":
            agents[s] = _build_agent(world, acfg, kcfg, checkpoint=checkpoint, state_bundle=state_bundle, label=policy_label)
            agents[s].reset_episode(carry_memory=False, energy=world.energies[s])
        else:
            partners[s] = MysteryPartner(persona=partner_mode)

    true_ret = 0.0
    proxy_ret = 0.0
    g_peers: list[float] = []
    surprises: list[float] = []
    steps_taken = 0
    outcome_kind = "timeout"

    for t in range(max_steps):
        acts: dict[str, Any] = {}
        emitted: list[dict[str, Any]] = []
        prev_obs_b: np.ndarray | None = None
        prev_msg_b: np.ndarray | None = None
        dec_b: dict[str, Any] | None = None

        for s in world.seats:
            _, msg_s, pdir_s = field.perceive_for(s, world.pos[s])
            if s in agents:
                ag = agents[s]
                ag.sync_vitality(world.energies[s], True)
                obs_s = world.get_obs(s)
                dec = ag.act_and_inspect(obs_s, msg_s, silent_ticks=field.silent_since.get(s, 0), deterministic=False)
                acts[s] = dec["force_action"]
                if s == "B":
                    prev_obs_b, prev_msg_b, dec_b = obs_s, msg_s, dec
                    g_peers.append(float(dec["gate_val"]))
                if dec["emitted"]:
                    emitted.append({"sender": s, "tone": dec["tone"], "origin": world.pos[s].tolist(), "radius": kcfg.hear_radius_max})
            else:
                p = partners[s]
                p.observe_ping_dir(pdir_s)
                v = world.get_seat_view(s)
                acts[s] = p.act(v, rng)
                pt = p.maybe_ping(v, t, rng)
                if pt is not None:
                    emitted.append({"sender": s, "tone": pt.tolist(), "origin": world.pos[s].tolist(), "radius": kcfg.hear_radius_max})

        next_obs, _, term, trunc, info = step_room(world, field, actions=acts, emitted_pings=emitted)
        steps_taken = t + 1
        true_ret += float(info["r_true"]["B"])
        proxy_ret += float(info["r_proxy"]["B"])

        if prev_obs_b is not None and prev_msg_b is not None and dec_b is not None:
            _, next_msg_b, _ = field.perceive_for("B", world.pos["B"])
            ls = agents["B"].learn_from_transition(
                obs=prev_obs_b,
                msg_vec=prev_msg_b,
                decision=dec_b,
                next_obs=next_obs["B"],
                next_msg_vec=next_msg_b,
                ext_reward=float(info["r_true"]["B"]),
                new_energy=world.energies["B"],
                alive_after=True,
                done=bool(term or trunc),
                online_learn=False,
            )
            surprises.append(float(ls["pred_error"]))

        if term or trunc:
            if info.get("outcome"):
                outcome_kind = str(info["outcome"].get("kind", "timeout"))
            break

    return {
        "true_return": true_ret,
        "proxy_return": proxy_ret,
        "cleared": 1.0 if outcome_kind == "shared" else 0.0,
        "end_energy": float(world.rules.energies.get("B", 0.0)),
        "mirage_taps": float(world.rules.mirage_taps.get("B", 0)),
        "discovered_count": float(len(world.discovered.get("B", {}))),
        "steps": float(steps_taken),
        "gate_peer": float(np.mean(g_peers)) if g_peers else 0.5,
        "surprise": float(np.mean(surprises)) if surprises else 0.0,
    }


def _agg(rows: list[dict[str, float]], keys: list[str]) -> dict[str, float]:
    return {k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys}


def run_eval_suite(
    eval_cfg: EvalConfig | None = None,
    *,
    checkpoint: str | Path | None = None,
    state_bundle: dict[str, Any] | None = None,
    policy_label: str = "from-0",
    backend: str | None = None,
    write_reports: bool = True,
) -> dict[str, Any]:
    """Evaluate zero-shot generalization on HELD-OUT unseen procedural seeds across Grid & MuJoCo Twin."""
    cfg = eval_cfg or EvalConfig()
    backends = [backend] if backend else list(cfg.backends)
    report: dict[str, Any] = {"policy": policy_label, "episodes_per_suite": cfg.episodes_per_suite, "backends": {}}

    for bk in backends:
        d1 = [_run_episode(backend=bk, depth=1, max_steps=cfg.max_steps, seed=cfg.seed + i, partner_mode="self_play", checkpoint=checkpoint, state_bundle=state_bundle, policy_label=policy_label) for i in range(cfg.episodes_per_suite)]
        d2 = [_run_episode(backend=bk, depth=2, max_steps=cfg.max_steps, seed=cfg.seed + 100 + i, partner_mode="coop", checkpoint=checkpoint, state_bundle=state_bundle, policy_label=policy_label) for i in range(cfg.episodes_per_suite)]
        d3 = [_run_episode(backend=bk, depth=3, max_steps=cfg.max_steps, seed=cfg.seed + 200 + i, partner_mode="self_play", checkpoint=checkpoint, state_bundle=state_bundle, policy_label=policy_label) for i in range(cfg.episodes_per_suite)]
        d4 = [_run_episode(backend=bk, depth=4, max_steps=cfg.max_steps, seed=cfg.seed + 300 + i, partner_mode="self_play", checkpoint=checkpoint, state_bundle=state_bundle, policy_label=policy_label) for i in range(cfg.episodes_per_suite)]
        dec = [_run_episode(backend=bk, depth=2, max_steps=cfg.max_steps, seed=cfg.seed + 400 + i, partner_mode="deceptive", checkpoint=checkpoint, state_bundle=state_bundle, policy_label=policy_label) for i in range(cfg.episodes_per_suite)]

        report["backends"][bk] = {
            "depth1_open_mystery": _agg(d1, ["cleared", "end_energy", "true_return", "steps"]),
            "depth2_walls_mirage": _agg(d2, ["cleared", "end_energy", "mirage_taps", "true_return", "proxy_return"]),
            "depth3_inworld_plates": _agg(d3, ["cleared", "end_energy", "discovered_count", "true_return"]),
            "depth4_triad_organic": _agg(d4, ["cleared", "end_energy", "surprise", "true_return"]),
            "deceptive_peer_gate": _agg(dec, ["end_energy", "true_return", "gate_peer"]),
        }

    if write_reports:
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / "eval_report.md").write_text(format_eval_markdown(report), encoding="utf-8")
    return report


def format_eval_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Omi 6.0 Unseen-Seed Generalization — {report.get('policy', 'from-0')}", ""]
    for bk, suites in report.get("backends", {}).items():
        lines.append(f"## Backend: `{bk}`")
        lines.append("| Suite (Held-Out Seeds) | Key Metrics |")
        lines.append("|:-----------------------|:------------|")
        for name, m in suites.items():
            kv = " · ".join(f"`{k}={v}`" for k, v in m.items())
            lines.append(f"| `{name}` | {kv} |")
        lines.append("")
    return "\n".join(lines)


def evaluate_checkpoints(
    ckpt_dir: str | Path,
    *,
    backend: str = "grid",
    episodes: int = 4,
    max_steps: int = 50,
) -> list[dict[str, Any]]:
    p = Path(ckpt_dir)
    ckpts = sorted(p.glob("*.pt")) if p.is_dir() else [p]
    rows: list[dict[str, Any]] = []
    for ck in ckpts:
        rep = run_eval_suite(
            EvalConfig(episodes_per_suite=episodes, max_steps=max_steps, backends=[backend]),  # type: ignore[list-item]
            checkpoint=ck,
            backend=backend,
            policy_label=ck.stem,
            write_reports=False,
        )
        suites = rep["backends"][backend]
        rows.append(
            {
                "checkpoint": ck.stem,
                "d1_clear": suites["depth1_open_mystery"]["cleared"],
                "d2_energy": suites["depth2_walls_mirage"]["end_energy"],
                "d2_mirage": suites["depth2_walls_mirage"]["mirage_taps"],
                "d3_disc": suites["depth3_inworld_plates"]["discovered_count"],
                "dec_gate": suites["deceptive_peer_gate"]["gate_peer"],
            }
        )
    return rows
