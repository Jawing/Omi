"""Verification experiments, ablations, and OmiBench suite for Omi."""

from eval.ablations import run_ablations
from eval.benchmark import ks_exp1_statistic, run_omibench
from eval.experiments import (
    exp_closed_loop_speech_vs_ignored,
    exp_coherent_vs_noise,
    exp_friend_circle_per_peer_and_unified_memory,
    exp_hotswap_and_backward_compatibility,
    exp_idle_consolidation_and_drift_recovery,
    exp_pause_vs_ghosting,
    exp_silence_respect_fuel_autopause_and_manual_pause,
    exp_spam_and_repetition_immunity,
    exp_token_adaptation_non_forgetting_and_persistence,
    run_all_experiments,
)
from eval.report import HardwareEnergyMeter, format_diff, load_artifacts, sync_trackio

__all__ = [
    "HardwareEnergyMeter",
    "exp_closed_loop_speech_vs_ignored",
    "exp_coherent_vs_noise",
    "exp_friend_circle_per_peer_and_unified_memory",
    "exp_hotswap_and_backward_compatibility",
    "exp_idle_consolidation_and_drift_recovery",
    "exp_pause_vs_ghosting",
    "exp_silence_respect_fuel_autopause_and_manual_pause",
    "exp_spam_and_repetition_immunity",
    "exp_token_adaptation_non_forgetting_and_persistence",
    "format_diff",
    "ks_exp1_statistic",
    "load_artifacts",
    "run_ablations",
    "run_all_experiments",
    "run_omibench",
    "sync_trackio",
]
