"""Open-weight model hotswap registry sharing one frozen base model across agents (plus CI mock)."""

from __future__ import annotations

from typing import Any

from config import SubstrateConfig
from substrates.base import MetabolicCost, WorldNormSubstrate
from substrates.hf_open import HFOpenSubstrate
from substrates.micro import MicroStatisticalSubstrate


class SubstrateRouter:
    """Hotswap registry for open-weight World Norm substrates sharing ONE frozen base model across Omis."""

    def __init__(self, cfg: SubstrateConfig | None = None) -> None:
        self.cfg = cfg or SubstrateConfig()
        self.substrates: dict[str, WorldNormSubstrate] = {}
        self.ema_cost: dict[str, float] = {}
        self.call_counts: dict[str, int] = {}

        # Fast deterministic CI test fixture + transparent open-weight HuggingFace models (lazy loaded)
        self.register(MicroStatisticalSubstrate(name="micro"))
        self.register(
            HFOpenSubstrate(
                model_id=self.cfg.hf_instruct_model,
                name="hf_instruct",
                is_base_model=False,
                device=self.cfg.device,
                lora_rank=self.cfg.lora_rank,
                lora_top_k_layers=self.cfg.lora_top_k_layers,
                lora_alpha=self.cfg.lora_alpha,
                lora_lr=self.cfg.lora_lr,
                lora_weight_decay=self.cfg.lora_weight_decay,
                kl_target=self.cfg.kl_target,
                kl_init_gamma=self.cfg.kl_init_gamma,
                ema_tau_sec=self.cfg.ema_tau_sec,
            )
        )
        self.register(
            HFOpenSubstrate(
                model_id=self.cfg.hf_base_model,
                name="hf_base",
                is_base_model=True,
                device=self.cfg.device,
                lora_rank=self.cfg.lora_rank,
                lora_top_k_layers=self.cfg.lora_top_k_layers,
                lora_alpha=self.cfg.lora_alpha,
                lora_lr=self.cfg.lora_lr,
                lora_weight_decay=self.cfg.lora_weight_decay,
                kl_target=self.cfg.kl_target,
                kl_init_gamma=self.cfg.kl_init_gamma,
                ema_tau_sec=self.cfg.ema_tau_sec,
            )
        )

        self.active_name: str = self.cfg.active_substrate if self.cfg.active_substrate in self.substrates else "hf_instruct"

    def register(self, sub: WorldNormSubstrate) -> None:
        self.substrates[sub.name] = sub
        self.ema_cost.setdefault(sub.name, float(sub.nominal_cost))
        self.call_counts.setdefault(sub.name, 0)

    def set_active(self, name: str) -> str:
        if name in self.substrates:
            self.active_name = name
            self.cfg.active_substrate = name
        return self.active_name

    def get(self, name: str | None = None) -> WorldNormSubstrate:
        key = name or self.active_name
        return self.substrates.get(key) or self.substrates[self.active_name]

    def record_cost(self, cost: MetabolicCost) -> None:
        k = cost.substrate
        prev = self.ema_cost.get(k, cost.c_scalar)
        self.ema_cost[k] = 0.75 * prev + 0.25 * float(cost.c_scalar)
        self.call_counts[k] = self.call_counts.get(k, 0) + 1

    def reset_all_adapters(self) -> None:
        """Reset all per-node adapters and cost EMAs while keeping loaded frozen weights intact."""
        for name, sub in self.substrates.items():
            sub.clear_adapters()
            self.ema_cost[name] = float(sub.nominal_cost)
            self.call_counts[name] = 0

    def list_info(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name, sub in self.substrates.items():
            d = sub.info()
            d["active"] = (name == self.active_name)
            d["ema_cost"] = round(float(self.ema_cost.get(name, sub.nominal_cost)), 4)
            d["calls"] = int(self.call_counts.get(name, 0))
            out.append(d)
        return out
