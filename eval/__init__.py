"""Empirical verification suite for Omi Chat."""

from eval.experiments import (
    exp_coherent_vs_noise,
    exp_marl_grounding,
    exp_pause_vs_ghosting,
    exp_silence_respect_and_metabolic_death,
    exp_wirehead_recovery,
    run_all_experiments,
)

__all__ = [
    "exp_coherent_vs_noise",
    "exp_marl_grounding",
    "exp_pause_vs_ghosting",
    "exp_silence_respect_and_metabolic_death",
    "exp_wirehead_recovery",
    "run_all_experiments",
]
