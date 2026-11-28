"""Central pure-physics configuration for Omi Chat (Omi 11.0).

Zero handcrafted reward tables, zero persona prompt adjectives, zero artificial gate heads.
Everything reduces to one symmetric continuous-time Free-Energy law:

    J = (1 / T) * [ sum_j I(A_j ; B | W) - beta * integral c(a_t) dt ]

with simulated finite metabolic energy reservoir E(t) integrating J_t:

    dE / dt = I_rel(t) - beta * c(a_t),    E(t) <= 0  =>  metabolic halt (simulated death).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class SubstrateConfig:
    """Multi-model World Norm router: transparent local open-weights (Base & Instruct) + pluggable Ollama / HTTP APIs."""

    active_substrate: str = "hf_instruct"  # "hf_instruct" | "hf_base" | "ollama" | "openai" | "gemini" | "anthropic" | "micro"
    hf_instruct_model: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    hf_base_model: str = "HuggingFaceTB/SmolLM2-135M"
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    api_provider: str = "openai"  # "openai" | "gemini" | "anthropic"
    api_url: str = ""
    api_model: str = ""
    api_key: str = ""
    best_of_k: int = 3
    max_new_tokens: int = 64
    steering_scale: float = 0.35

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["api_key"] = "***" if self.api_key else ""
        return d


@dataclass
class ChatPhysicsConfig:
    """Irreducible Space x Time x Simulated Metabolism physics."""

    latent_dim: int = 32               # Compact semantic vector projected from substrate hidden state
    action_latent_dim: int = 8         # Unlabeled continuous expressive vector z_act in R^8
    hidden_dim: int = 64               # Recurrent GRU relational memory state h_t
    metabolic_beta: float = 0.35       # Exchange weight beta in J = I_rel - beta * c(a_t)
    basal_cost_per_sec: float = 0.0015 # Continuous basal stillness burn per second while alive
    self_play_cost: float = 0.06       # Simulated internal rehearsal compute burn
    energy_init: float = 2.0           # Starting finite metabolic energy reserve E(0)
    energy_max: float = 4.0            # Maximum energy reserve E_max
    allow_death: bool = True           # E(t) <= 0 => simulated metabolic death (halt)
    world_cadence_rate: float = 0.025  # Generic World Norm baseline rate Lambda_P (~40s expected wait)
    heartbeat_sec: float = 3.5         # Continuous-time autonomous background heartbeat (seconds)
    max_context_turns: int = 12        # Rolling window passed to World Norm substrate
    n_sandboxes: int = 3               # Parallel sandboxed Omi branches
    log_dir: str | None = "runs/omi_chat"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RLConfig:
    """From-0 recurrent policy + unbiased fast online MLE for residual Space-Time predictor Delta_psi."""

    lr_policy: float = 3.0e-3
    lr_predictor: float = 5.0e-3
    gamma: float = 0.96
    gae_lambda: float = 0.92
    clip_eps: float = 0.2
    entropy_coef: float = 0.004        # Gentle exploration that does NOT force spamming over learned silence
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    online_update_every: int = 4
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
