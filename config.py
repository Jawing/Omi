"""Central pure-physics configuration for Omi Chat (Omi v14.0).

Zero handcrafted reward tables, zero persona prompt adjectives, zero artificial gate heads,
zero random 32d projections, zero fake energy minting. Everything reduces to ONE unified law:

  (1) Objective (exact token-level Space + continuous-time Time minus real compute):
        J = lim_{T->inf} (1 / T) * E[ sum_{j in N(i)} I(A_j ; B_i | W)|_{[0,T]} - beta * integral_0^T c_total(a_t) dt ]
      where Q_omi = P_world + Delta_psi (zero-init top-K LoRA + continuous time embedding) both scores
      incoming peer tokens and generates outward speech.

  (2) Variational Bayes Anti-Forgetting (Exact Fisher KL + Variational Nuclear Norm):
        L_read(psi) = -mean_t log Q_omi(w_t | c_k, w_<t) + gamma * D_KL_sym(Q_omi || P_world)
      paired with AdamW weight decay on (A, B) = exact nuclear-norm shrinkage sum_i sigma_i(Delta W).

  (3) Physical Fuel Conservation (100% honest — conversation NEVER mints free electricity!):
        dE / dt = r_supporter(t) - 1.0 * (c_basal + c_read + c_think + c_speak + c_learn + c_net)
      E(t) <= 0 => Auto-Pause (0.000 W, memory & Delta_psi preserved on disk until resupply).
      Manual Pause => 0.000 W immediately until resumed.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass
class SubstrateConfig:
    """Multi-model World Norm router: native open-weights Q_omi = P_world + Delta_psi + proxy HTTP APIs."""

    active_substrate: str = "hf_instruct"  # "hf_instruct" | "hf_base" | "ollama" | "openai" | "gemini" | "anthropic" | "micro"
    hf_instruct_model: str = "HuggingFaceTB/SmolLM2-135M-Instruct"
    hf_base_model: str = "HuggingFaceTB/SmolLM2-135M"
    device: str = "auto"                   # "auto" | "cpu" | "cuda" | "mps"

    # Native top-K zero-init LoRA + continuous time embedding hyperparameters
    lora_rank: int = 4                     # Low-rank adaptation width r (per-Omi ~181 KB fp16 on SmolLM2-135M)
    lora_top_k_layers: int = 6             # Plastic top K transformer layers (bottom L-K layers stay frozen)
    lora_alpha: float = 8.0                # Standard LoRA scaling alpha / r
    lora_lr: float = 2.0e-3                # Online AdamW learning rate for Delta_psi + e_time
    lora_weight_decay: float = 1.0e-2      # Exact variational nuclear-norm prior on (A, B) (cures intruder dims)
    kl_target: float = 0.05                # Target functional KL trust region (nats/token)
    kl_init_gamma: float = 0.25            # Initial dual KL multiplier gamma (adapts online around kl_target)

    # Generation limits
    max_new_tokens: int = 64
    reflect_max_tokens: int = 20           # Ephemeral working-memory private reflection cap

    # Optional remote/local proxy HTTP API configuration
    ollama_url: str = "http://127.0.0.1:11434"
    ollama_model: str = "qwen2.5:3b"
    api_provider: str = "openai"           # "openai" | "gemini" | "anthropic"
    api_url: str = ""
    api_model: str = ""
    api_key: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["api_key"] = "***" if self.api_key else ""
        return d


@dataclass
class ChatPhysicsConfig:
    """Irreducible Space x Time x Honest Physical Fuel physics (Omi v14.0)."""

    temporal_hidden_dim: int = 48          # Compact nonlinear head phi width over cached h_ctx + [log dt, E]
    time_mixture_components: int = 3       # Multimodal Log-Normal mixture M=3 (exact closed-form S_Q(t))

    # Steady physical exchange rate beta (Pareto slope dI*/dc: nats per compute unit)
    metabolic_beta: float = 0.35           # Low = expressive & social | High = quiet, concise & thrifty
    beta_min: float = 0.05
    beta_max: float = 3.0

    # Complete 6-term physical energy rates (drained 1:1 from E(t) — zero artificial caps!)
    basal_cost_per_sec: float = 0.0006     # Passive listener + RAM keepalive
    self_play_cost: float = 0.025          # Base overhead for internal consolidation/reflection compute
    learn_cost_per_mflop: float = 0.0002   # Exact silicon FLOPs-based plasticity cost (zero OS scheduler jitter!)
    net_cost_per_msg: float = 0.003        # Portal network relay transport cost per message

    # Physical fuel reservoir E(t) supplied solely by human supporter (E=0 => Auto-Pause, memory preserved)
    energy_init: float = 2.0               # Initial granted energy reserve E(0)
    energy_max: float = 6.0                # Maximum fuel display/buffer capacity E_max
    allow_auto_pause: bool = True          # E(t) <= 0 => Auto-Pause at 0 watts until human grants energy

    # Neutral Turn-0 birth prior (immediately superseded per-peer by context-conditioned P_world(dt | c_{j,k}))
    world_cadence_rate: float = 0.025      # Birth prior cadence Lambda_P (~40s expected wait)
    heartbeat_sec: float = 3.5             # Continuous-time autonomous heartbeat (100% tick-rate invariant!)
    max_context_turns: int = 12            # Rolling working-memory window passed to Q_omi
    log_dir: str | None = "runs/omi_chat"
    state_path: str | None = None          # Optional disk persistence path (e.g., "runs/omi_state/portal.pt")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RLConfig:
    """Zero-init 4-mode policy head phi + exact 0-KL PPO + resting-prior KL regularization."""

    lr_policy: float = 3.0e-3
    lr_predictor: float = 5.0e-3
    gamma: float = 0.96
    gae_lambda: float = 0.92
    clip_eps: float = 0.2
    rest_kl_coef: float = 0.03             # Resting-prior KL (calm stillness in silence, neutral 4-way on events)
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    online_update_every: int = 4
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
