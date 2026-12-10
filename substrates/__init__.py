"""Open-weight World Norm substrates (Q_omi = P_world + Delta_psi) and deterministic CI test fixture."""

from substrates.base import MetabolicCost, TurnScore, WorldNormSubstrate
from substrates.hf_open import HFOpenSubstrate, OmiLoRAAdapter
from substrates.micro import (
    MicroStatisticalSubstrate,
    empirical_world_log_prob,
    empirical_world_token_lps,
    hash_semantic_vec,
)
from substrates.router import SubstrateRouter

__all__ = [
    "HFOpenSubstrate",
    "MetabolicCost",
    "MicroStatisticalSubstrate",
    "OmiLoRAAdapter",
    "SubstrateRouter",
    "TurnScore",
    "WorldNormSubstrate",
    "empirical_world_log_prob",
    "empirical_world_token_lps",
    "hash_semantic_vec",
]
