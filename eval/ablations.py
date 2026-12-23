"""Controlled adaptation ablations and Pareto beta frontier sweep.

Compares:
  1. Regularized online adapter (token NLL + adaptive symmetric KL + AdamW weight decay)
  2. Frozen base model baseline (Delta_psi = 0)
  3. Unconstrained online LoRA (kl_gamma = 0, weight_decay = 0)
  4. Pareto beta sweep across {0.10, 0.35, 1.50}
"""

from __future__ import annotations

import argparse
import json
from typing import Any

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.mind import MODE_SILENCE


def run_ablations(
    substrate: str = "hf_instruct",
    seed: int = 42,
    *,
    hf_model: str | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    domain_turns = [
        "We tuned the alpine weather station telemetry for steady winter gusts.",
        "Winter barometric pressure intervals shape how our alpine weather station conserves power.",
        "Overnight telemetry logs show the alpine weather station holding calibration steadily.",
        "Every mountain forecast depends on reliable alpine weather station instrumentation.",
    ]
    probe_personal = "Our alpine weather station telemetry logs winter barometric pressure intervals."
    probe_general = "The bakery on the corner sells warm sourdough loaves every Friday morning."

    def _eval_adaptation(label: str, *, freeze: bool = False, kl_gamma: float = 0.25, weight_decay: float = 1e-2) -> dict[str, Any]:
        sub_cfg = SubstrateConfig(
            active_substrate=substrate,
            device=device,
            lora_lr=0.0 if freeze else 2.5e-3,
            lora_weight_decay=weight_decay,
            kl_init_gamma=kl_gamma,
            kl_target=100.0 if kl_gamma == 0.0 else 0.05,
        )
        sub_cfg.apply_model_override(hf_model)
        room = OmiChatRoom(
            physics=ChatPhysicsConfig(log_dir=None, allow_auto_pause=False),
            substrate_cfg=sub_cfg,
            rl_cfg=RLConfig(seed=seed),
        )
        for _epoch in range(3):
            for t in domain_turns:
                if freeze:
                    room.router.get().score_turn(t, room.context[-8:], node_id=room.node_id)
                    room.context.append({"sender": "You", "text": t, "t_rel": 0.0})
                else:
                    room.send_message("You", t, dt_override=20.0, force_mode=MODE_SILENCE)

        sub = room.router.get()
        ts_p = sub.score_turn(probe_personal, [], node_id=room.node_id)
        ts_g = sub.score_turn(probe_general, [], node_id=room.node_id)
        st = sub.adapter_stats(room.node_id)
        return {
            "variant": label,
            "personal_i_space": round(ts_p.i_space, 4),
            "general_kl_forgetting": round(ts_g.kl_div, 5),
            "general_i_space": round(ts_g.i_space, 4),
            "delta_norm": round(st["delta_norm"], 4),
        }

    adaptation_ablation = [
        _eval_adaptation("regularized_kl_weight_decay", freeze=False, kl_gamma=0.35, weight_decay=2e-2),
        _eval_adaptation("frozen_base_model", freeze=True, kl_gamma=0.35, weight_decay=2e-2),
        _eval_adaptation("unconstrained_mle", freeze=False, kl_gamma=0.0, weight_decay=0.0),
    ]

    # Pareto beta frontier sweep under exact continuous-time telescoping (varying exchange rate beta)
    pareto_sweep: list[dict[str, Any]] = []
    for beta in (0.10, 0.35, 1.50):
        sub_cfg = SubstrateConfig(active_substrate="micro", device=device)
        room = OmiChatRoom(
            physics=ChatPhysicsConfig(log_dir=None, metabolic_beta=beta, energy_init=5.0, allow_auto_pause=False),
            substrate_cfg=sub_cfg,
            rl_cfg=RLConfig(seed=seed, lr_policy=1.5e-2, online_update_every=2),
        )
        active_actions = 0
        n_ticks = 60
        for _ in range(n_ticks):
            snap_t = room.tick_continuous(dt_beat_override=4.0, allow_idle_consolidate=False)
            if snap_t["metrics"]["mode"] != "hold_silence":
                active_actions += 1
        pareto_sweep.append(
            {
                "beta": beta,
                "active_action_rate": round(active_actions / float(n_ticks), 4),
                "express_rate_hz": round(float(room.mind.last_express_rate_hz), 5),
                "total_fuel_burned": round(float(room.cum_cost), 4),
                "mean_j": round(room.cum_j / max(1, room.step_count), 4),
            }
        )

    default_cfg = SubstrateConfig(active_substrate=substrate, device=device)
    default_cfg.apply_model_override(hf_model)
    model_name = (
        "micro-token-ci"
        if substrate == "micro"
        else (default_cfg.hf_base_model if substrate == "hf_base" else default_cfg.hf_instruct_model)
    )

    return {
        "substrate": substrate,
        "model": model_name,
        "seed": seed,
        "adaptation_ablation": adaptation_ablation,
        "pareto_beta_sweep": pareto_sweep,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--substrate", default="hf_instruct")
    p.add_argument("--model", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    print(json.dumps(run_ablations(substrate=args.substrate, seed=args.seed, hf_model=args.model, device=args.device), indent=2))
