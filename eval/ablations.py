"""Controlled adaptation ablations and Pareto beta frontier sweep.

Compares:
  1. Regularized online adapter (token NLL + adaptive symmetric KL + AdamW weight decay)
  2. Frozen base model baseline (Delta_psi = 0)
  3. Unconstrained online LoRA (kl_gamma = 0, weight_decay = 0)
  4. Pareto beta sweep across {0.10, 0.35, 1.50}
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
from typing import Any

import torch

from config import ChatPhysicsConfig, RLConfig, SubstrateConfig
from core.channel import OmiChatRoom
from core.mind import MODE_SILENCE
from eval.report import collect_run_provenance
from substrates.hf_open import HFOpenSubstrate
from substrates.router import SubstrateRouter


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

    # Share ONE frozen base model in VRAM across all 3 adaptation variants (avoids 3x weight reload & T4 OOM)
    base_cfg = SubstrateConfig(active_substrate=substrate, device=device)
    base_cfg.apply_model_override(hf_model)
    shared_router = SubstrateRouter(base_cfg)

    def _eval_adaptation(
        label: str,
        *,
        router: SubstrateRouter,
        freeze: bool = False,
        kl_gamma: float = 0.25,
        weight_decay: float = 1e-2,
    ) -> dict[str, Any]:
        router.reset_all_adapters()
        router.set_active(substrate)
        sub_obj = router.get()
        if isinstance(sub_obj, HFOpenSubstrate):
            sub_obj.lora_lr = 0.0 if freeze else 2.5e-3
            sub_obj.lora_weight_decay = float(weight_decay)
            sub_obj.kl_init_gamma = float(kl_gamma)
            sub_obj.kl_target = 100.0 if kl_gamma == 0.0 else 0.05

        room = OmiChatRoom(
            physics=ChatPhysicsConfig(log_dir=None, allow_auto_pause=False),
            substrate_cfg=base_cfg,
            rl_cfg=RLConfig(seed=seed),
            router=router,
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
        res = {
            "variant": label,
            "personal_i_space": round(ts_p.i_space, 4),
            "general_kl_forgetting": round(ts_g.kl_div, 5),
            "general_i_space": round(ts_g.i_space, 4),
            "delta_norm": round(st["delta_norm"], 4),
            "eff_lr": round(float(st.get("eff_lr", 0.0)), 6),
        }
        print(
            f"[ablate] {label}: personal_I={res['personal_i_space']:+.3f} "
            f"general_KL={res['general_kl_forgetting']:.4f} ||Δψ||={res['delta_norm']:.3f} eff_lr={res['eff_lr']:.6f}",
            file=sys.stderr,
            flush=True,
        )
        return res

    try:
        adaptation_ablation = [
            _eval_adaptation("regularized_kl_weight_decay", router=shared_router, freeze=False, kl_gamma=0.35, weight_decay=2e-2),
            _eval_adaptation("frozen_base_model", router=shared_router, freeze=True, kl_gamma=0.35, weight_decay=2e-2),
            _eval_adaptation("unconstrained_mle", router=shared_router, freeze=False, kl_gamma=0.0, weight_decay=0.0),
        ]
    finally:
        shared_router.reset_all_adapters()
        del shared_router
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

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

    model_name = (
        "micro-token-ci"
        if substrate == "micro"
        else (base_cfg.hf_base_model if substrate == "hf_base" else base_cfg.hf_instruct_model)
    )

    return {
        "substrate": substrate,
        "model": model_name,
        "seed": seed,
        **collect_run_provenance(device, substrate=substrate),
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
