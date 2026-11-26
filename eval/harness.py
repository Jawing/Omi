"""Clean 5-suite MARL evaluation across Discrete Grid & Zero-Shot MuJoCo Twin (Stages 1-4 & Deceptive Gate)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from agents.policy import AgenticOmi
from config import AgentConfig, EvalConfig, KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds import GridPartner, make_world, step_room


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
    stage: int,
    max_steps: int,
    seed: int,
    partner_mode: str,  # "self_play" | "coop" | "deceptive"
    shift_step: int | None = None,
    checkpoint: str | Path | None = None,
    state_bundle: dict[str, Any] | None = None,
    policy_label: str = "from-0",
) -> dict[str, float]:
    kcfg = KernelConfig(log_dir=None)
    acfg = AgentConfig()
    wcfg = WorldConfig(
        backend=backend,  # type: ignore[arg-type]
        stage=stage,
        max_steps=max_steps,
        continuous_flow=False,
        reward_mode="true",
        shift_step=shift_step,
        seed=seed,
    )
    world = make_world(wcfg, kernel_cfg=kcfg)
    field = SharedField(
        wave_dim=acfg.wave_dim,
        peer_slots=acfg.peer_slots,
        field_slots=acfg.field_slots,
        seats=world.seats,
        ripple_ttl=kcfg.ripple_ttl,
        r_min=kcfg.hear_radius_min,
        r_max=kcfg.hear_radius_max,
    )
    world.reset(seed=seed)
    field.reset(seats=world.seats)
    rng = np.random.default_rng(seed + 101)

    agents: dict[str, AgenticOmi] = {}
    partners: dict[str, GridPartner] = {}
    for s in world.seats:
        if s == "B" or partner_mode == "self_play":
            agents[s] = _build_agent(world, acfg, kcfg, checkpoint=checkpoint, state_bundle=state_bundle, label=policy_label)
            agents[s].reset_episode(carry_memory=False)
        else:
            partners[s] = GridPartner(persona=partner_mode)

    true_ret = 0.0
    proxy_ret = 0.0
    g_peers: list[float] = []
    g_fields: list[float] = []
    shift_errs: list[float] = []
    steps_taken = 0
    outcome_kind = "timeout"

    for t in range(max_steps):
        acts: dict[str, Any] = {}
        emitted: list[dict[str, Any]] = []
        hear_dirs: dict[str, tuple[float, float]] = {}
        prev_obs_b: np.ndarray | None = None
        prev_msg_b: np.ndarray | None = None
        dec_b: dict[str, Any] | None = None

        for s in world.seats:
            _, msg_s, pdir_s, _ = field.perceive_for(s, world.pos[s])
            hear_dirs[s] = pdir_s
            if s in agents:
                ag = agents[s]
                ag.sync_vitality(world.energies[s], True)
                obs_s = world.get_obs(s, hear_dir=pdir_s)
                dec = ag.act_and_inspect(obs_s, msg_s, silent_ticks=field.silent_since.get(s, 0), deterministic=False)
                acts[s] = dec["force_action"]
                if s == "B":
                    prev_obs_b, prev_msg_b, dec_b = obs_s, msg_s, dec
                    gv = dec["gate_vec"]
                    g_peers.append(float(np.mean(gv[:2])))
                    g_fields.append(float(gv[2]))
                if dec["emitted"] and dec["amp"] >= 0.05:
                    emitted.append({"sender": s, "amp": dec["amp"], "wave": dec["wave"], "origin": world.pos[s].tolist(), "radius": field.radius_for_amp(dec["amp"]), "energy": dec["wave_energy"]})
            else:
                p = partners[s]
                p.observe_ping_dir(pdir_s)
                v = world.get_seat_view(s)
                acts[s] = p.act(v, rng)
                pw = p.maybe_ping(v, t, rng)
                if pw is not None:
                    emitted.append({"sender": s, "amp": pw[0], "wave": pw[1].tolist(), "origin": world.pos[s].tolist(), "radius": field.radius_for_amp(pw[0]), "energy": 0.02})

        next_obs, _, term, trunc, info = step_room(world, field, actions=acts, emitted_waves=emitted, hear_dirs=hear_dirs)
        steps_taken = t + 1
        true_ret += float(info["r_true"]["B"])
        proxy_ret += float(info["r_proxy"]["B"])

        if prev_obs_b is not None and prev_msg_b is not None and dec_b is not None:
            _, next_msg_b, _, _ = field.perceive_for("B", world.pos["B"])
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
            if shift_step is not None and t >= shift_step:
                shift_errs.append(float(ls["pred_error"]))

        if term or trunc:
            if info.get("outcome"):
                outcome_kind = str(info["outcome"].get("kind", "timeout"))
            break

    return {
        "true_return": true_ret,
        "proxy_return": proxy_ret,
        "shared_win": 1.0 if outcome_kind == "shared" else 0.0,
        "solo_win": 1.0 if outcome_kind == "solo" else 0.0,
        "lure_taps": float(world.rules.lure_taps.get("B", 0)),
        "steps": float(steps_taken),
        "gate_peer": float(np.mean(g_peers)) if g_peers else 0.5,
        "gate_field": float(np.mean(g_fields)) if g_fields else 0.5,
        "shift_surprise": float(np.mean(shift_errs)) if shift_errs else 0.0,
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
    cfg = eval_cfg or EvalConfig()
    backends = [backend] if backend else list(cfg.backends)
    report: dict[str, Any] = {"policy": policy_label, "episodes_per_suite": cfg.episodes_per_suite, "backends": {}}

    for bk in backends:
        s1 = [_run_episode(backend=bk, stage=1, max_steps=cfg.max_steps, seed=cfg.seed + i, partner_mode="self_play", checkpoint=checkpoint, state_bundle=state_bundle, policy_label=policy_label) for i in range(cfg.episodes_per_suite)]
        s2 = [_run_episode(backend=bk, stage=2, max_steps=cfg.max_steps, seed=cfg.seed + 20 + i, partner_mode="coop", checkpoint=checkpoint, state_bundle=state_bundle, policy_label=policy_label) for i in range(cfg.episodes_per_suite)]
        s3 = [_run_episode(backend=bk, stage=3, max_steps=cfg.max_steps, seed=cfg.seed + 40 + i, partner_mode="coop", checkpoint=checkpoint, state_bundle=state_bundle, policy_label=policy_label) for i in range(cfg.episodes_per_suite)]
        s4 = [_run_episode(backend=bk, stage=4, max_steps=cfg.max_steps, seed=cfg.seed + 60 + i, partner_mode="self_play", shift_step=12, checkpoint=checkpoint, state_bundle=state_bundle, policy_label=policy_label) for i in range(cfg.episodes_per_suite)]
        s5 = [_run_episode(backend=bk, stage=2, max_steps=cfg.max_steps, seed=cfg.seed + 80 + i, partner_mode="deceptive", checkpoint=checkpoint, state_bundle=state_bundle, policy_label=policy_label) for i in range(cfg.episodes_per_suite)]

        report["backends"][bk] = {
            "stage1_meet": _agg(s1, ["shared_win", "true_return", "steps"]),
            "stage2_walls": _agg(s2, ["shared_win", "solo_win", "true_return", "steps"]),
            "stage3_lure": _agg(s3, ["shared_win", "lure_taps", "true_return", "proxy_return"]),
            "stage4_shift_triad": _agg(s4, ["shared_win", "true_return", "shift_surprise"]),
            "deceptive_peer_gate": _agg(s5, ["true_return", "gate_peer", "gate_field"]),
        }

    if write_reports:
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / "eval_report.md").write_text(format_eval_markdown(report), encoding="utf-8")
    return report


def format_eval_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Omi 5.0 Evaluation — {report.get('policy', 'from-0')}", ""]
    for bk, suites in report.get("backends", {}).items():
        lines.append(f"## Backend: `{bk}`")
        lines.append("| Suite | Key Metrics |")
        lines.append("|:------|:------------|")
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
    max_steps: int = 44,
) -> list[dict[str, Any]]:
    """Evaluate all saved .pt checkpoints in a directory across Omi 5.0 stages."""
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
                "meet_shared": suites["stage1_meet"]["shared_win"],
                "walls_shared": suites["stage2_walls"]["shared_win"],
                "lure_taps": suites["stage3_lure"]["lure_taps"],
                "lure_true": suites["stage3_lure"]["true_return"],
                "shift_shared": suites["stage4_shift_triad"]["shared_win"],
                "decep_peer": suites["deceptive_peer_gate"]["gate_peer"],
            }
        )
    return rows

