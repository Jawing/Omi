"""Unified token-level World Norm & plastic Q_omi = P_world + Delta_psi substrate contract (Omi v14.0)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class MetabolicCost:
    """Directly measured physical compute / latency / token dissipation for an action."""

    substrate: str
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    flops_m: float = 0.0     # Estimated mega-FLOPs
    cost_usd: float = 0.0
    c_scalar: float = 0.0    # Unified real metabolic burn entered into J = I_rel - beta * c(a_t)

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(self).items()}


@dataclass
class TurnScore:
    """Strictly prequential token-level evaluation of an incoming peer utterance under Q_omi vs P_world."""

    world_log_prob: float            # Mean token log P_world(w_t | c_k, w_<t)
    omi_log_prob: float              # Mean token log Q_omi(w_t | h_k, c_k, w_<t)
    i_space: float                   # Exact token-level I_space = omi_log_prob - world_log_prob
    kl_div: float                    # Live functional divergence D_KL(Q_omi || P_world)
    h_ctx: np.ndarray                # Real contextual final-layer hidden state [hidden_size] (unit-normalized)
    world_entropy_cap: float         # Natural upper bound -world_log_prob (H_world)
    n_target_tokens: int             # Number of scored tokens in incoming utterance
    cost: MetabolicCost


class WorldNormSubstrate(ABC):
    """Pretrained World Norm P_world paired with isolated per-Omi plastic adapters Delta_psi[node_id].

    Strict First-Principles Contract:
      - ZERO hidden personality adjectives or persona system prompts.
      - Exact neutral birth: at step 0, Delta_psi === 0 => Q_omi === P_world identically (I_space === 0).
      - Native open-weights tier (`whitebox`) runs exact token-level top-K LoRA + continuous time embeddings.
      - Proxy HTTP tier (`blackbox`) runs zero-persona remote generation + empirical token-level scoring.
      - Fast CI mock tier (`micro`) implements the identical token-level interface for sub-second unit tests.
    """

    name: str = "base"
    tier: str = "whitebox"  # "whitebox" | "blackbox" | "micro"
    model_id: str = ""
    nominal_cost: float = 0.10

    @property
    @abstractmethod
    def hidden_size(self) -> int:
        """Dimensionality d of real contextual hidden state h_ctx returned by this substrate."""

    @abstractmethod
    def score_turn(
        self,
        text: str,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        node_id: str = "default",
        thought_text: str = "",
    ) -> TurnScore:
        """Strictly prequential out-of-sample token-level evaluation of `text` BEFORE updating Delta_psi."""

    @abstractmethod
    def learn_read_step(
        self,
        text: str,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        node_id: str = "default",
        steps: int = 1,
    ) -> dict[str, float]:
        """Update per-Omi Delta_psi[node_id] via Variational Free Energy (token NLL + KL + nuclear-norm decay)."""

    def learn_speak_pg_step(
        self,
        reply_text: str,
        context: list[dict[str, Any]],
        advantage: float,
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        node_id: str = "default",
    ) -> dict[str, float]:
        """Causal clipped token-level policy gradient on Omi's own generated tokens weighted by realized advantage."""
        _ = (reply_text, context, advantage, dt_peer_sec, dt_omi_sec, node_id)
        return {"loss": 0.0, "kl": 0.0, "mflops": 0.0}

    def compute_forward_ci(
        self,
        text: str,
        ctx_with_omi: list[dict[str, Any]],
        ctx_without_omi: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        node_id: str = "default",
    ) -> float:
        """Exact counterfactual token-level Forward Causal Influence I(Omi -> Peer | W)."""
        _ = (text, ctx_with_omi, ctx_without_omi, dt_peer_sec, dt_omi_sec, node_id)
        return 0.0

    @abstractmethod
    def generate(
        self,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        max_new_tokens: int = 48,
        node_id: str = "default",
        thought_text: str = "",
        is_reflection: bool = False,
    ) -> tuple[str, np.ndarray, dict[str, Any], MetabolicCost]:
        """Generate outward speech (or ephemeral private reflection) directly from adapted Q_omi[node_id]."""

    def encode_context(
        self,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 40.0,
        dt_omi_sec: float = 40.0,
        node_id: str = "default",
        thought_text: str = "",
    ) -> np.ndarray:
        """Refresh contextual hidden state h_ctx after consolidation or reflection without mutating weights."""
        _ = (context, dt_peer_sec, dt_omi_sec, node_id, thought_text)
        return np.zeros(self.hidden_size, dtype=np.float32)

    def adapter_compatibility(self, node_a: str, node_b: str) -> float:
        """Empirical mutual-information compatibility in [0, 1] from learned adapter alignment."""
        _ = (node_a, node_b)
        return 0.5

    def adapter_stats(self, node_id: str = "default") -> dict[str, float]:
        _ = node_id
        return {"delta_norm": 0.0, "kl_last": 0.0, "kl_gamma": 0.0, "updates": 0.0, "n_params": 0.0}

    def reset_adapter(self, node_id: str = "default") -> None:
        _ = node_id

    def export_adapter(self, node_id: str = "default") -> dict[str, Any]:
        _ = node_id
        return {}

    def load_adapter(self, node_id: str, state: dict[str, Any]) -> None:
        _ = (node_id, state)

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tier": self.tier,
            "model_id": self.model_id,
            "nominal_cost": round(float(self.nominal_cost), 4),
            "hidden_size": int(self.hidden_size),
        }
