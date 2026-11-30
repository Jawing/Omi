"""Pluggable World Norm substrates: native open-weights Q_omi = P_world + Delta_psi, zero-dep HTTP proxies & CI mock."""

from substrates.base import MetabolicCost, TurnScore, WorldNormSubstrate
from substrates.hf_open import HFOpenSubstrate, OmiLoRAAdapter
from substrates.http_api import HTTPSubstrate, empirical_world_log_prob, empirical_world_token_lps, hash_semantic_vec
from substrates.micro import MicroStatisticalSubstrate
from substrates.router import SubstrateRouter

__all__ = [
    "HFOpenSubstrate",
    "HTTPSubstrate",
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
