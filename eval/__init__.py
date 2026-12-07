"""Verification experiments and ablation suite for Omi."""

from eval.ablations import run_ablations
from eval.experiments import (
    exp_closed_loop_speech_vs_ignored,
    exp_coherent_vs_noise,
    exp_friend_circle_per_peer_and_unified_memory,
    exp_hotswap_and_backward_compatibility,
    exp_pause_vs_ghosting,
    exp_silence_respect_fuel_autopause_and_manual_pause,
    exp_spam_and_repetition_immunity,
    exp_token_adaptation_non_forgetting_and_persistence,
    exp_wirehead_recovery,
    run_all_experiments,
)

__all__ = [
    "exp_closed_loop_speech_vs_ignored",
    "exp_coherent_vs_noise",
    "exp_friend_circle_per_peer_and_unified_memory",
    "exp_hotswap_and_backward_compatibility",
    "exp_pause_vs_ghosting",
    "exp_silence_respect_fuel_autopause_and_manual_pause",
    "exp_spam_and_repetition_immunity",
    "exp_token_adaptation_non_forgetting_and_persistence",
    "exp_wirehead_recovery",
    "run_ablations",
    "run_all_experiments",
]
