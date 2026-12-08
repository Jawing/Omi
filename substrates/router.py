"""Model substrate router sharing one local base model across agents alongside optional HTTP endpoints."""

from __future__ import annotations

from typing import Any

from config import SubstrateConfig
from substrates.base import MetabolicCost, WorldNormSubstrate
from substrates.hf_open import HFOpenSubstrate
from substrates.http_api import HTTPSubstrate
from substrates.micro import MicroStatisticalSubstrate


class SubstrateRouter:
    """Routes across configured World Norm substrates while sharing ONE frozen base model in RAM/VRAM across Omis."""

    def __init__(self, cfg: SubstrateConfig | None = None) -> None:
        self.cfg = cfg or SubstrateConfig()
        self.substrates: dict[str, WorldNormSubstrate] = {}
        self.ema_cost: dict[str, float] = {}
        self.call_counts: dict[str, int] = {}

        # Fast CI/test token mock + transparent HuggingFace open-weights (lazy loaded!) + local Ollama proxy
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
        self.register(
            HTTPSubstrate(
                name="ollama",
                provider="ollama",
                model_id=self.cfg.ollama_model,
                base_url=self.cfg.ollama_url,
            )
        )
        if self.cfg.api_key or self.cfg.api_url:
            self.register_api(
                provider=self.cfg.api_provider,
                model_id=self.cfg.api_model,
                base_url=self.cfg.api_url,
                api_key=self.cfg.api_key,
            )

        self.active_name: str = self.cfg.active_substrate if self.cfg.active_substrate in self.substrates else "hf_instruct"

    def register(self, sub: WorldNormSubstrate) -> None:
        self.substrates[sub.name] = sub
        self.ema_cost.setdefault(sub.name, float(sub.nominal_cost))
        self.call_counts.setdefault(sub.name, 0)

    def register_api(self, *, provider: str, model_id: str, base_url: str = "", api_key: str = "") -> str:
        prov = (provider or "openai").strip().lower()
        name = f"api_{prov}"
        self.register(
            HTTPSubstrate(
                name=name,
                provider=prov,
                model_id=model_id,
                base_url=base_url,
                api_key=api_key,
            )
        )
        self.cfg.api_provider = prov
        self.cfg.api_model = model_id
        self.cfg.api_url = base_url
        self.cfg.api_key = api_key
        return name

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

    def list_info(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for name, sub in self.substrates.items():
            d = sub.info()
            d["active"] = (name == self.active_name)
            d["ema_cost"] = round(float(self.ema_cost.get(name, sub.nominal_cost)), 4)
            d["calls"] = int(self.call_counts.get(name, 0))
            out.append(d)
        return out
