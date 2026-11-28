"""Pluggable World Norm substrates: transparent white-box HuggingFace open-weights, zero-dep HTTP APIs, micro fallback & metabolic router."""

from substrates.base import MetabolicCost, WorldNormSubstrate
from substrates.hf_open import HFOpenSubstrate
from substrates.http_api import HTTPSubstrate, hash_semantic_32d
from substrates.micro import MicroStatisticalSubstrate
from substrates.router import SubstrateRouter

__all__ = [
    "HFOpenSubstrate",
    "HTTPSubstrate",
    "MetabolicCost",
    "MicroStatisticalSubstrate",
    "SubstrateRouter",
    "WorldNormSubstrate",
    "hash_semantic_32d",
]
