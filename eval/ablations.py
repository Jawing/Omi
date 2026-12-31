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
from eval.report import HardwareEnergyMeter, collect_run_provenance, mean_std, parse_seeds
from substrates.hf_open import HFOpenSubstrate
from substrates.router import SubstrateRouter


def run_ablations(
    substrate: str = "hf_instruct",
    seed: int = 42,
    *,
    seeds: list[int] | None = None,
    hf_model: str | None = None,
    device: str = "auto",
) -> dict[str, Any]:
    seed_list = [int(s) for s in seeds] if seeds else [int(seed)]
    domain_turns = [
        "We tuned the alpine weather station telemetry for steady winter gusts.",
        "Winter barometric pressure intervals shape how our alpine weather station conserves power.",
        "Overnight telemetry logs show the alpine weather station holding calibration steadily.",
        "Every mountain forecast depends on reliable alpine weather station instrumentation.",
    ]
    probe_personal = "Our alpine weather station telemetry logs winter barometric pressure intervals."
    probe_general = "The bakery on the corner sells warm sourdough loaves every Friday morning."

    # Share ONE frozen base model in VRAM across all variants and seeds (avoids duplicate weight reload & OOM)
    base_cfg = SubstrateConfig(active_substrate=substrate, device=device)
    base_cfg.apply_model_override(hf_model)
    model_name = (
        "micro-token-ci"
        if substrate == "micro"
        else (base_cfg.hf_base_model if substrate == "hf_base" else base_cfg.hf_instruct_model)
    )
    prov = collect_run_provenance(device, substrate=substrate, model_id=model_name)
    shared_router = SubstrateRouter(base_cfg)

    def _eval_adaptation(
        label: str,
        *,
        router: SubstrateRouter,
        run_seed: int,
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
            rl_cfg=RLConfig(seed=run_seed),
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
            f"[ablate seed={run_seed}] {label}: personal_I={res['personal_i_space']:+.3f} "
            f"general_KL={res['general_kl_forgetting']:.4f} ||Δψ||={res['delta_norm']:.3f} eff_lr={res['eff_lr']:.6f}",
            file=sys.stderr,
            flush=True,
        )
        return res

    seed_runs: list[dict[str, Any]] = []
    with HardwareEnergyMeter(active_cuda=(prov["device"] == "cuda")) as hw:
        try:
            for cur_seed in seed_list:
                adaptation_ablation = [
                    _eval_adaptation(
                        "regularized_kl_weight_decay",
                        router=shared_router,
                        run_seed=cur_seed,
                        freeze=False,
                        kl_gamma=0.35,
                        weight_decay=2e-2,
                    ),
                    _eval_adaptation(
                        "frozen_base_model",
                        router=shared_router,
                        run_seed=cur_seed,
                        freeze=True,
                        kl_gamma=0.35,
                        weight_decay=2e-2,
                    ),
                    _eval_adaptation(
                        "unconstrained_mle",
                        router=shared_router,
                        run_seed=cur_seed,
                        freeze=False,
                        kl_gamma=0.0,
                        weight_decay=0.0,
                    ),
                ]
                # Pareto beta frontier sweep under exact continuous-time telescoping (varying exchange rate beta)
                pareto_sweep: list[dict[str, Any]] = []
                for beta in (0.10, 0.35, 1.50):
                    sub_cfg = SubstrateConfig(active_substrate="micro", device=device)
                    room = OmiChatRoom(
                        physics=ChatPhysicsConfig(log_dir=None, metabolic_beta=beta, energy_init=5.0, allow_auto_pause=False),
                        substrate_cfg=sub_cfg,
                        rl_cfg=RLConfig(seed=cur_seed, lr_policy=1.5e-2, online_update_every=2),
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
                seed_runs.append(
                    {
                        "seed": cur_seed,
                        "adaptation_ablation": adaptation_ablation,
                        "pareto_beta_sweep": pareto_sweep,
                    }
                )
        finally:
            shared_router.reset_all_adapters()
            del shared_router
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if len(seed_runs) == 1:
        return {
            "substrate": substrate,
            "model": model_name,
            "seed": seed_list[0],
            **prov,
            "hardware": hw.summary(),
            "adaptation_ablation": seed_runs[0]["adaptation_ablation"],
            "pareto_beta_sweep": seed_runs[0]["pareto_beta_sweep"],
        }

    # Multi-seed aggregation: preserve mean metrics in canonical lists + std maps for uncertainty bars
    agg_adapt: list[dict[str, Any]] = []
    agg_adapt_std: dict[str, dict[str, float]] = {}
    variant_names = [str(r["variant"]) for r in seed_runs[0]["adaptation_ablation"]]
    for v_idx, vname in enumerate(variant_names):
        v_rows = [sr["adaptation_ablation"][v_idx] for sr in seed_runs]
        row_mean: dict[str, Any] = {"variant": vname}
        row_std: dict[str, float] = {}
        for k, digits in (
            ("personal_i_space", 4),
            ("general_kl_forgetting", 5),
            ("general_i_space", 4),
            ("delta_norm", 4),
            ("eff_lr", 6),
        ):
            st = mean_std([float(r[k]) for r in v_rows])
            row_mean[k] = round(st["mean"], digits)
            row_std[k] = round(st["std"], digits)
        agg_adapt.append(row_mean)
        agg_adapt_std[vname] = row_std

    agg_pareto: list[dict[str, Any]] = []
    agg_pareto_std: dict[str, dict[str, float]] = {}
    for p_idx, pt0 in enumerate(seed_runs[0]["pareto_beta_sweep"]):
        beta_v = float(pt0["beta"])
        p_rows = [sr["pareto_beta_sweep"][p_idx] for sr in seed_runs]
        p_mean: dict[str, Any] = {"beta": beta_v}
        p_std: dict[str, float] = {}
        for k, digits in (
            ("active_action_rate", 4),
            ("express_rate_hz", 5),
            ("total_fuel_burned", 4),
            ("mean_j", 4),
        ):
            st = mean_std([float(r[k]) for r in p_rows])
            p_mean[k] = round(st["mean"], digits)
            p_std[k] = round(st["std"], digits)
        agg_pareto.append(p_mean)
        agg_pareto_std[f"{beta_v:.2f}"] = p_std

    return {
        "substrate": substrate,
        "model": model_name,
        "seed": seed_list[0],
        "seeds": seed_list,
        **prov,
        "hardware": hw.summary(),
        "adaptation_ablation": agg_adapt,
        "adaptation_ablation_std": agg_adapt_std,
        "pareto_beta_sweep": agg_pareto,
        "pareto_beta_sweep_std": agg_pareto_std,
        "seed_runs": seed_runs,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--substrate", default="hf_instruct")
    p.add_argument("--model", default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--seeds", default=None, help="Optional comma-separated seeds (e.g. 42,43,44)")
    args = p.parse_args()
    print(
        json.dumps(
            run_ablations(
                substrate=args.substrate,
                seed=args.seed,
                seeds=parse_seeds(args.seed, args.seeds),
                hf_model=args.model,
                device=args.device,
            ),
            indent=2,
        )
    )
