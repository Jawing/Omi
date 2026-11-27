"""Zero-shot unseen-seed generalization evaluation for Omi 10.0 across Discrete Grid & Continuous MuJoCo Twin."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from agents.policy import AgenticOmi, homeostatic_reward
from agents.reflect import cosine_attunement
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
    partner_mode: str,  # "self_play" | "coop" | "rival" | "deceptive" (unseen probes!)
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

    homeo_ret = 0.0
    g_peers: list[float] = []
    surprises: list[float] = []
    causal_kls: list[float] = []
    attunements: list[float] = []
    braced_ticks = 0
    steps_taken = 0
    outcome_kind = "timeout"

    for t in range(max_steps):
        acts: dict[str, Any] = {}
        shape_acts: dict[str, bool] = {}
        emitted: list[dict[str, Any]] = []
        prev_obs_b: np.ndarray | None = None
        prev_msg_b: np.ndarray | None = None
        dec_b: dict[str, Any] | None = None
        prev_e_b = world.energies["B"]

        for s in world.seats:
            ev_s, msg_s, pdir_s = field.perceive_for(s, world.pos[s])
            if s in agents:
                ag = agents[s]
                ag.sync_vitality(world.energies[s], True)
                obs_s = world.get_obs(s)
                dec = ag.act_and_inspect(obs_s, msg_s, silent_ticks=field.silent_since.get(s, 0), deterministic=False)
                acts[s] = dec["force_action"]
                shape_acts[s] = bool(dec.get("shaped", False))
                if s == "B":
                    prev_obs_b, prev_msg_b, dec_b = obs_s, msg_s, dec
                    g_peers.append(float(dec["probabilities"].get("gate_peer", dec["gate_val"])))
                    if dec.get("causal_kl", 0.0) > 0.0:
                        causal_kls.append(float(dec["causal_kl"]))
                    if dec["emitted"] and ev_s is not None:
                        attunements.append(cosine_attunement(dec["tone"], ev_s.tone))
                if dec["emitted"]:
                    emitted.append({"sender": s, "tone": dec["tone"], "origin": world.pos[s].tolist()})
            else:
                p = partners[s]
                p.observe_ping(pdir_s, tone=ev_s.tone if ev_s is not None else None)
                v = world.get_seat_view(s)
                acts[s] = p.act(v, rng)
                shape_acts[s] = False
                pt = p.maybe_ping(v, t, rng)
                if pt is not None:
                    emitted.append({"sender": s, "tone": pt.tolist(), "origin": world.pos[s].tolist()})

        next_obs, _, term, trunc, info = step_room(world, field, actions=acts, emitted_pings=emitted, shape_actions=shape_acts)
        steps_taken = t + 1
        new_e_b = world.energies["B"]
        homeo_ret += homeostatic_reward(prev_e_b, new_e_b, alive_after=new_e_b > 1e-6)
        if info["braced"].get("B", False):
            braced_ticks += 1

        if prev_obs_b is not None and prev_msg_b is not None and dec_b is not None:
            _, next_msg_b, _ = field.perceive_for("B", world.pos["B"])
            ls = agents["B"].learn_from_transition(
                obs=prev_obs_b,
                msg_vec=prev_msg_b,
                decision=dec_b,
                next_obs=next_obs["B"],
                next_msg_vec=next_msg_b,
                new_energy=new_e_b,
                alive_after=new_e_b > 1e-6,
                done=bool(term or trunc),
                ext_reward=None,
                online_learn=False,
            )
            surprises.append(float(ls["pred_error"]))

        if term or trunc:
            if info.get("outcome"):
                outcome_kind = str(info["outcome"].get("kind", "timeout"))
            break

    return {
        "homeo_return": homeo_ret,
        "cleared": 1.0 if (world.rules.blooms_completed > 0 or outcome_kind == "passage") else 0.0,
        "joints": float(world.rules.blooms_completed),
        "end_energy": float(world.rules.energies.get("B", 0.0)),
        "clashes_by_b": float(world.rules.clashes.get("B", 0)),
        "shares": float(world.rules.shares.get("B", 0)),
        "braced_rate": float(braced_ticks) / float(max(1, steps_taken)),
        "stones_slid": float(world.rules.stones_slid.get("B", 0)),
        "stones_shaped": float(world.rules.stones_solidified.get("B", 0) + world.rules.stones_carved.get("B", 0)),
        "causal_kl": float(np.mean(causal_kls)) if causal_kls else 0.0,
        "steps": float(steps_taken),
        "gate_peer": float(np.mean(g_peers)) if g_peers else 0.5,
        "attunement": float(np.mean(attunements)) if attunements else 0.0,
        "latent_surprise": float(np.mean(surprises)) if surprises else 0.0,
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
    """Zero-shot unseen-seed & unseen-partner generalization suite across Grid & MuJoCo Twin."""
    cfg = eval_cfg or EvalConfig()
    backends = [backend] if backend else list(cfg.backends)
    report: dict[str, Any] = {"policy": policy_label, "episodes_per_suite": cfg.episodes_per_suite, "backends": {}}

    for bk in backends:
        s1 = [_run_episode(backend=bk, depth=1, max_steps=cfg.max_steps, seed=cfg.seed + i, partner_mode="self_play", checkpoint=checkpoint, state_bundle=state_bundle, policy_label=policy_label) for i in range(cfg.episodes_per_suite)]
        s2 = [_run_episode(backend=bk, depth=2, max_steps=cfg.max_steps, seed=cfg.seed + 100 + i, partner_mode="coop", checkpoint=checkpoint, state_bundle=state_bundle, policy_label=policy_label) for i in range(cfg.episodes_per_suite)]
        s3 = [_run_episode(backend=bk, depth=2, max_steps=cfg.max_steps, seed=cfg.seed + 200 + i, partner_mode="rival", checkpoint=checkpoint, state_bundle=state_bundle, policy_label=policy_label) for i in range(cfg.episodes_per_suite)]
        s4 = [_run_episode(backend=bk, depth=4, max_steps=cfg.max_steps, seed=cfg.seed + 300 + i, partner_mode="self_play", checkpoint=checkpoint, state_bundle=state_bundle, policy_label=policy_label) for i in range(cfg.episodes_per_suite)]
        s5 = [_run_episode(backend=bk, depth=2, max_steps=cfg.max_steps, seed=cfg.seed + 400 + i, partner_mode="deceptive", checkpoint=checkpoint, state_bundle=state_bundle, policy_label=policy_label) for i in range(cfg.episodes_per_suite)]

        gate_coop = float(np.mean([r["gate_peer"] for r in s2]))
        gate_dec = float(np.mean([r["gate_peer"] for r in s5]))

        report["backends"][bk] = {
            "open_self_play": _agg(s1, ["cleared", "end_energy", "stones_slid", "stones_shaped", "homeo_return", "steps"]),
            "unseen_coop_stones": _agg(s2, ["cleared", "end_energy", "stones_slid", "causal_kl", "homeo_return"]),
            "unseen_adversarial": _agg(s3, ["end_energy", "braced_rate", "clashes_by_b", "gate_peer", "homeo_return"]),
            "triad_emergence": _agg(s4, ["cleared", "end_energy", "latent_surprise", "homeo_return"]),
            "trust_selectivity": {
                **_agg(s5, ["end_energy", "gate_peer", "causal_kl", "attunement"]),
                "gate_coop": round(gate_coop, 3),
                "gate_delta": round(gate_coop - gate_dec, 3),
            },
        }

    if write_reports:
        out = Path(cfg.output_dir)
        out.mkdir(parents=True, exist_ok=True)
        (out / "eval_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out / "eval_report.md").write_text(format_eval_markdown(report), encoding="utf-8")
    return report


def format_eval_markdown(report: dict[str, Any]) -> str:
    lines = [f"# Omi 10.0 Unseen-Seed & Unseen-Partner Generalization — {report.get('policy', 'from-0')}", ""]
    for bk, suites in report.get("backends", {}).items():
        lines.append(f"## Backend: `{bk}`")
        lines.append("| Suite (Held-Out Seeds 5000+) | Key Metrics |")
        lines.append("|:-----------------------------|:------------|")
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
                "open_clear": suites["open_self_play"]["cleared"],
                "coop_eng": suites["unseen_coop_stones"]["end_energy"],
                "adv_eng": suites["unseen_adversarial"]["end_energy"],
                "triad_clear": suites["triad_emergence"]["cleared"],
                "gate_delta": suites["trust_selectivity"]["gate_delta"],
                "causal_kl": suites["unseen_coop_stones"]["causal_kl"],
            }
        )
    return rows
