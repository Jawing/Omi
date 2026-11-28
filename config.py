"""Central pure-physics configuration for Omi Chat (Omi 11.0).

Zero handcrafted reward tables, zero persona prompt adjectives, zero spatial game rules.
Everything reduces to one symmetric continuous-time Free-Energy law:

    J = (1 / T) * [ sum_j I(A_j ; B | W) - beta * integral c(a_t) dt ]

where I(A; B | W) is estimated via a neutral zero-initialized residual over the World Norm P_world
across both Semantic Space (x_k) and Continuous Time / Silence Continuity (S_Q(t) = P(dt > t)).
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
    best_of_k: int = 3  # Strict Tier-1 Best-of-K latent selection for black-box HTTP APIs (zero persona prompts!)
    max_new_tokens: int = 48
    steering_scale: float = 0.35  # Unlabeled residual-stream steering magnitude (starts neutral around z_act=0)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["api_key"] = "***" if self.api_key else ""
        return d


@dataclass
class ChatPhysicsConfig:
    """Irreducible Space x Time x Metabolism physics (no game board, no artificial rules)."""

    latent_dim: int = 32               # Compact semantic vector projected from substrate hidden state
    action_latent_dim: int = 8         # Unlabeled continuous expressive vector z_act in R^8 (zero named traits!)
    hidden_dim: int = 64               # Recurrent GRU relational memory state h_t
    metabolic_beta: float = 0.18       # Physical compute/latency dissipation weight beta in J = I_rel - beta * C
    idle_cost_per_beat: float = 0.002  # Near-zero quiet presence metabolism
    world_cadence_rate: float = 0.025  # Generic World Norm baseline arrival rate Lambda_P (~40s expected reply)
    heartbeat_sec: float = 2.5         # Continuous-time background heartbeat (seconds)
    max_context_turns: int = 12        # Rolling window passed to World Norm substrate
    n_sandboxes: int = 3               # Multi-version sandboxed Omi lineage (self-play & un-wireheading!)
    log_dir: str | None = "runs/omi_chat"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RLConfig:
    """From-0 recurrent policy + unbiased fast supervised online MLE for residual Space-Time predictor Delta_psi."""

    lr_policy: float = 1.5e-3
    lr_predictor: float = 5.0e-3       # Faster online MLE so residual Delta_psi warms cleanly from neutral 0
    gamma: float = 0.96
    gae_lambda: float = 0.92
    clip_eps: float = 0.2
    entropy_coef: float = 0.018
    gate_entropy_coef: float = 0.008
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    online_update_every: int = 4
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
