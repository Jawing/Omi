"""Central pure-physics configuration for Omi Chat (Omi 13.0).

Zero handcrafted reward tables, zero persona prompt adjectives, zero artificial gate heads,
zero artificial privacy walls, zero fake energy minting. Everything reduces to:

  (1) Objective:
        J = lim_{T->inf} (1 / T) * E[ sum_{j in N(i)} I(A_j ; B_i | W)|_{[0,T]} - beta * integral_0^T c_total(a_t) dt ]
      where beta is the steady physical exchange rate (Pareto slope dI*/dc: nats per compute unit)
      chosen by the human/platform profile (low beta = expressive & social, high beta = quiet & thrifty).

  (2) Physical Fuel Conservation (100% honest — conversation NEVER mints free electricity!):
        dE / dt = r_supporter(t) - 1.0 * (c_basal + c_read + c_think + c_speak + c_learn + c_net)
      E(t) <= 0 => Auto-Pause (0 watts, memory preserved until human resupplies energy or resets).
      Manual Pause => 0.000 watts immediately until human resumes.

  (3) Human-Controlled Social Circle N(i):
      Each user chooses their Friend Circle (with compatibility recommendations and human final say).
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
    """Irreducible Space x Time x Honest Physical Fuel physics (Omi 13.0)."""

    latent_dim: int = 32               # Compact semantic vector projected from substrate hidden state
    action_latent_dim: int = 8         # Unlabeled continuous expressive vector z_act in R^8
    hidden_dim: int = 64               # Recurrent GRU relational memory state h_t

    # Steady physical exchange rate beta (Pareto slope dI*/dc: nats per compute unit)
    metabolic_beta: float = 0.35       # Low = expressive & social | High = quiet, concise & thrifty
    beta_min: float = 0.05
    beta_max: float = 3.0

    # Complete 6-term physical energy rates (drained 1:1 from E(t) — zero artificial caps!)
    basal_cost_per_sec: float = 0.0006  # Passive listener + RAM keepalive (~55m on E=2.0, ~1.8h on E=4.0)
    self_play_cost: float = 0.04        # Internal GRU rehearsal compute cost
    learn_cost_per_mflop: float = 0.0002 # Exact silicon FLOPs-based plasticity cost (zero OS scheduler jitter!)
    net_cost_per_msg: float = 0.003     # Portal network relay transport cost per message

    # Physical fuel reservoir E(t) supplied solely by human supporter (E=0 => Auto-Pause, memory preserved)
    energy_init: float = 2.0           # Initial granted energy reserve E(0)
    energy_max: float = 6.0            # Maximum fuel display/buffer capacity E_max
    allow_auto_pause: bool = True      # E(t) <= 0 => Auto-Pause at 0 watts until human grants energy

    # Neutral Turn-0 birth prior (immediately superseded per-peer by context-conditioned P_world(· | c_{j,k}))
    world_cadence_rate: float = 0.025  # Birth prior cadence Lambda_P (~40s expected wait)
    heartbeat_sec: float = 3.5         # Continuous-time autonomous heartbeat (100% tick-rate invariant!)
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
    rest_kl_coef: float = 0.03         # Resting-prior KL (calm in silence, prevents premature Turn-4 mutism!)
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    online_update_every: int = 4
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
