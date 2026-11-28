"""Central pure-physics configuration for Omi Chat (Omi 12.0).

Zero handcrafted reward tables, zero persona prompt adjectives, zero artificial gate heads,
zero hardcoded English word lists. Everything reduces to one symmetric continuous-time Free-Energy law:

    J = lim_{T->inf} (1 / T) * E[ sum_j I(A_j ; B | W)|_{[0,T]} - beta * integral_0^T c(a_t) dt ]

with context-conditioned World Norm P_world(x_k, dt_k | c_k), self-adapting Lagrangian beta
for physical power budget B, simulated finite metabolic energy reservoir E(t) integrating:

    dE / dt = max(0, I_rel_ext(t)) - beta * c(a_t),    E(t) <= 0  =>  metabolic halt (death),

and a live Social Portal network of independent, mortal (User, Omi) nodes.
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
    """Irreducible Space x Time x Simulated Metabolism physics + Lagrangian power budget."""

    latent_dim: int = 32               # Compact semantic vector projected from substrate hidden state
    action_latent_dim: int = 8         # Unlabeled continuous expressive vector z_act in R^8
    hidden_dim: int = 64               # Recurrent GRU relational memory state h_t

    # Self-adapting Lagrangian multiplier beta for physical compute power budget B
    metabolic_beta: float = 0.35       # Initial / manual exchange rate beta in J = I_rel - beta * c(a_t)
    beta_auto: bool = True             # Online Lagrangian dual ascent: beta <- clip(beta + lr*(c_rate - B_eff))
    power_budget_rate: float = 0.015   # Target sustainable compute rate B (cost units / sec)
    beta_lr: float = 0.25              # Dual-ascent adaptation step size
    beta_min: float = 0.05             # Lower bound for numerical stability
    beta_max: float = 3.0              # Upper bound for numerical stability

    # Simulated virtual body (linear exact continuous-time basal burn -> live or die!)
    basal_cost_per_sec: float = 0.0015 # Continuous basal stillness burn per second (ZERO cap!)
    self_play_cost: float = 0.06       # Simulated internal rehearsal compute burn
    energy_init: float = 2.0           # Starting finite metabolic energy reserve E(0)
    energy_max: float = 4.0            # Maximum energy reserve E_max
    allow_death: bool = True           # E(t) <= 0 => irreversible simulated metabolic death (halt)

    # Neutral Turn-0 birth prior (immediately superseded by context-conditioned P_world(· | c_k))
    world_cadence_rate: float = 0.025  # Birth prior cadence Lambda_P (~40s expected wait)
    heartbeat_sec: float = 3.5         # Continuous-time autonomous heartbeat interval (tick-rate invariant!)
    max_context_turns: int = 12        # Rolling window passed to World Norm substrate
    log_dir: str | None = "runs/omi_chat"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RLConfig:
    """From-0 recurrent policy + unbiased fast online MLE + resting-prior KL regularization."""

    lr_policy: float = 3.0e-3
    lr_predictor: float = 5.0e-3
    gamma: float = 0.96
    gae_lambda: float = 0.92
    clip_eps: float = 0.2
    rest_kl_coef: float = 0.005        # KL regularization toward neutral resting prior (ZERO spam push!)
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    online_update_every: int = 4
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
