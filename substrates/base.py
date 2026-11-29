"""Base contract for pluggable World Norm substrates (open-weights white-box & strict Tier-1 black-box APIs)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass
from typing import Any, Callable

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


class WorldNormSubstrate(ABC):
    """Frozen (or plastic) pretrained World Norm P_world wrapped by Omi's from-0 relational core.

    Strict Zero-Predefinition Rule:
      - NO hidden personality adjectives or persona system prompts.
      - Open-weights white-box substrates accept unlabeled residual steering z_act in R^d and return exact token logprobs.
      - Black-box HTTP substrates map z_act strictly to physical sampling controls + Best-of-K latent selection.
    """

    name: str = "base"
    tier: str = "whitebox"  # "whitebox" | "blackbox" | "micro"
    model_id: str = ""
    nominal_cost: float = 0.10

    @abstractmethod
    def encode(self, text: str, context: list[dict[str, Any]] | None = None) -> np.ndarray:
        """Project text into a normalized latent_dim (32d) semantic vector."""

    @abstractmethod
    def world_log_prob(self, text: str, context: list[dict[str, Any]]) -> tuple[float, np.ndarray, MetabolicCost]:
        """Return (mean_log_prob_per_token, semantic_vec_32d, metabolic_cost) under the generic World Norm P_world."""

    @abstractmethod
    def generate(
        self,
        context: list[dict[str, Any]],
        z_act: np.ndarray,
        *,
        max_new_tokens: int = 48,
        scorer_fn: Callable[[str, np.ndarray], float] | None = None,
        node_id: str = "default",
    ) -> tuple[str, np.ndarray, dict[str, Any], MetabolicCost]:
        """Express outward given raw context + unlabeled latent z_act. Returns (text, emb_32d, meta, metabolic_cost)."""

    def distill_step(self, z_act: np.ndarray, target_emb: np.ndarray, lr: float = 0.02, *, node_id: str = "default") -> float:
        """Optional plastic fast-weights update isolated per Omi node_id (available on white-box open-weights substrates)."""
        _ = (z_act, target_emb, lr, node_id)
        return 0.0

    def info(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "tier": self.tier,
            "model_id": self.model_id,
            "nominal_cost": round(float(self.nominal_cost), 4),
        }
