"""Base interface for token-level world models and per-agent online adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np


@dataclass
class MetabolicCost:
    """Measured compute, token, and latency cost for an operation."""

    substrate: str
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    flops_m: float = 0.0
    cost_usd: float = 0.0
    c_scalar: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(self).items()}


@dataclass
class TurnScore:
    """Prequential token-level evaluation of an incoming turn under Q_omi vs P_world."""

    world_log_prob: float
    omi_log_prob: float
    i_space: float
    kl_div: float
    h_ctx: np.ndarray
    world_entropy_cap: float
    n_target_tokens: int
    cost: MetabolicCost


class WorldNormSubstrate(ABC):
    """Frozen pretrained base model P_world paired with per-agent online adapters Delta_psi[node_id].

    - No persona prompts are injected.
    - At initialization, Delta_psi = 0 so Q_omi = P_world (I_space = 0).
    - Local open weights (`whitebox`) run top-K LoRA + continuous-time embeddings.
    - HTTP APIs (`blackbox`) run remote generation with local token-level scoring.
    - Test mock (`micro`) provides a lightweight deterministic implementation for unit tests.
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
