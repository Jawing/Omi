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
    c_scalar: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, 5) if isinstance(v, float) else v) for k, v in asdict(self).items()}


@dataclass
class TurnScore:
    """Prequential token-level evaluation of an incoming turn a_k.

    Three exact distributions:
      (1) Q_omi(a_k | a_<k, b_<k, D_i, Delta_psi, dt)  — adapted model in full dialogue + memory bank
      (2) P_world(a_k | a_<k, b_<k)                    — frozen base model in same dialogue (KL anchor)
      (3) P_world(a_k | a_<k)                          — counterfactual world without Omi (MI baseline)

    Exact decomposition:
      i_space  = log(1) - log(3) = i_speech + i_adapt
      i_speech = log(2) - log(3) = I(B_<k -> A_k | a_<k, W)
      i_adapt  = log(1) - log(2) = I(Delta_psi, D_i; A_k | a_<k, b_<k, W)
    """

    world_log_prob: float
    omi_log_prob: float
    i_space: float
    kl_div: float
    h_ctx: np.ndarray
    world_entropy_cap: float
    n_target_tokens: int
    cost: MetabolicCost
    i_speech: float = 0.0
    i_adapt: float = 0.0


class WorldNormSubstrate(ABC):
    """Frozen pretrained base model P_world paired with per-agent online adapters Delta_psi[node_id].

    - No persona prompts are injected.
    - At birth (Delta_psi = 0, b_<k = empty, D_i = empty), (1) == (2) == (3) so I_space = 0 identically.
    - Local open weights (`whitebox`) run top-K LoRA + continuous-time embeddings.
    - Test mock (`micro`) provides a lightweight deterministic implementation for unit tests.
    """

    name: str = "base"
    tier: str = "whitebox"  # "whitebox" | "micro"
    model_id: str = ""
    nominal_cost: float = 0.10

    @property
    @abstractmethod
    def hidden_size(self) -> int:
        """Dimensionality d of contextual hidden state h_ctx returned by this substrate."""

    @abstractmethod
    def score_turn(
        self,
        text: str,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 20.0,
        dt_omi_sec: float = 20.0,
        node_id: str = "default",
        retrieved_memories: list[str] | None = None,
        sender: str = "You",
    ) -> TurnScore:
        """Strictly prequential out-of-sample evaluation of `text` BEFORE updating Delta_psi."""

    @abstractmethod
    def learn_read_step(
        self,
        text: str,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 20.0,
        dt_omi_sec: float = 20.0,
        node_id: str = "default",
        steps: int = 1,
        ema_dt_sec: float | None = None,
        sender: str = "You",
    ) -> dict[str, float]:
        """Online KL-anchored adaptation of Delta_psi[node_id] (token NLL + same-context KL + weight decay)."""

    def learn_speak_pg_step(
        self,
        reply_text: str,
        context: list[dict[str, Any]],
        advantage: float,
        *,
        dt_peer_sec: float = 20.0,
        dt_omi_sec: float = 20.0,
        node_id: str = "default",
    ) -> dict[str, float]:
        """Bounded KL-anchored token update on Omi's own reply weighted by realized advantage."""
        _ = (reply_text, context, advantage, dt_peer_sec, dt_omi_sec, node_id)
        return {"loss": 0.0, "kl": 0.0, "mflops": 0.0}

    @abstractmethod
    def generate(
        self,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 20.0,
        dt_omi_sec: float = 20.0,
        max_new_tokens: int = 64,
        node_id: str = "default",
        retrieved_memories: list[str] | None = None,
    ) -> tuple[str, np.ndarray, dict[str, Any], MetabolicCost]:
        """Generate outward speech directly from adapted Q_omi[node_id]."""

    def encode_context(
        self,
        context: list[dict[str, Any]],
        *,
        dt_peer_sec: float = 20.0,
        dt_omi_sec: float = 20.0,
        node_id: str = "default",
        retrieved_memories: list[str] | None = None,
    ) -> np.ndarray:
        """Refresh contextual hidden state h_ctx without mutating weights."""
        _ = (context, dt_peer_sec, dt_omi_sec, node_id, retrieved_memories)
        return np.zeros(self.hidden_size, dtype=np.float32)

    def adapter_compatibility(self, node_a: str, node_b: str) -> float:
        """Same-architecture adapter alignment in [0, 1] (0.5 when neutral or incomparable)."""
        _ = (node_a, node_b)
        return 0.5

    def adapter_stats(self, node_id: str = "default") -> dict[str, float]:
        _ = node_id
        return {"delta_norm": 0.0, "kl_last": 0.0, "kl_gamma": 0.0, "updates": 0.0, "n_params": 0.0}

    def reset_adapter(self, node_id: str = "default") -> None:
        _ = node_id

    def clear_adapters(self) -> None:
        """Reset all per-node adapters while preserving the loaded frozen base model."""
        self.reset_adapter("default")

    def export_adapter(self, node_id: str = "default") -> dict[str, Any]:
        _ = node_id
        return {}

    def load_adapter(self, node_id: str, state: dict[str, Any]) -> bool:
        """Restore adapter state if compatible with this substrate's model_id and tensor shapes."""
        _ = (node_id, state)
        return False

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tier": self.tier,
            "model_id": self.model_id,
            "nominal_cost": round(float(self.nominal_cost), 4),
            "hidden_size": int(self.hidden_size),
        }
