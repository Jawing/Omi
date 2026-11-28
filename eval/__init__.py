"""Empirical verification suite for Omi Chat (Omi 12.0)."""

from eval.experiments import (
    exp_coherent_vs_noise,
    exp_pause_vs_ghosting,
    exp_portal_social_network,
    exp_silence_respect_lagrangian_beta_and_death,
    exp_spam_and_repetition_immunity,
    exp_wirehead_recovery,
    run_all_experiments,
)

__all__ = [
    "exp_coherent_vs_noise",
    "exp_pause_vs_ghosting",
    "exp_portal_social_network",
    "exp_silence_respect_lagrangian_beta_and_death",
    "exp_spam_and_repetition_immunity",
    "exp_wirehead_recovery",
    "run_all_experiments",
]
