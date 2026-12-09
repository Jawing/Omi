"""Configuration for model substrates, continuous-time physics, and Semi-Markov optimization."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class SubstrateConfig:
    """World model and online adapter configuration."""

    active_substrate: str = "hf_instruct"  # "hf_instruct" | "hf_base" | "ollama" | "openai" | "gemini" | "anthropic" | "micro"
    hf_instruct_model: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    hf_base_model: str = "HuggingFaceTB/SmolLM2-135M"
    device: str = "auto"                   # "auto" | "cpu" | "cuda" | "mps"

    # Per-agent low-rank adapter and continuous-time embedding settings
    lora_rank: int = 4
    lora_top_k_layers: int = 6
    lora_alpha: float = 8.0
    lora_lr: float = 2.0e-3
    lora_weight_decay: float = 1.0e-2
    kl_target: float = 0.05
    kl_init_gamma: float = 0.25
    ema_tau_sec: float = 45.0  # Continuous-time Fast->Slow EMA consolidation time constant (seconds)

    # Generation token cap
    max_new_tokens: int = 64

    # Optional external HTTP model configuration
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    api_provider: str = "openai"           # "openai" | "gemini" | "anthropic"
    api_url: str = ""
    api_model: str = ""
    api_key: str = ""

    def apply_model_override(self, model_id: str | None) -> None:
        """Apply a CLI/API --model override to the active HuggingFace substrate (instruct or base)."""
        if not model_id:
            return
        if self.active_substrate == "hf_base":
            self.hf_base_model = model_id
        else:
            self.hf_instruct_model = model_id

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["api_key"] = "***" if self.api_key else ""
        return d


@dataclass
class ChatPhysicsConfig:
    """Continuous-time relational objective, episodic memory, and energy reservoir parameters."""

    temporal_hidden_dim: int = 48
    time_mixture_components: int = 3

    # Exchange rate beta between mutual information (nats) and energy expenditure
    metabolic_beta: float = 0.35
    beta_min: float = 0.05
    beta_max: float = 3.0

    # Physical resource rates contributing to total energy cost c(t)
    basal_cost_per_sec: float = 0.0006
    consolidate_cost: float = 0.025
    learn_cost_per_mflop: float = 0.0002
    net_cost_per_msg: float = 0.003

    # Finite energy reservoir E(t)
    energy_init: float = 2.0
    energy_max: float = 6.0
    allow_auto_pause: bool = True

    # Cold-start cadence prior before Turn 1 (adapts per peer thereafter) & memory settings
    world_cadence_rate: float = 0.05
    heartbeat_sec: float = 3.5
    max_context_turns: int = 12
    memory_max_records: int = 1024
    memory_top_k: int = 3
    idle_consolidate_interval_sec: float = 15.0
    log_dir: str | None = "runs/omi_chat"
    state_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RLConfig:
    """Continuous-time Semi-Markov policy and timing optimization settings."""

    lr_policy: float = 6.0e-3
    lr_predictor: float = 5.0e-3
    td_rho_per_sec: float = 1.0 / 86400.0  # Continuous-time discount rate rho (1/day -> exact tick invariance)
    avg_j_tau_sec: float = 1800.0          # Session-scale time constant (30m) for differential average net-rate J_bar
    clip_eps: float = 0.2
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    online_update_every: int = 2
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
