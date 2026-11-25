"""Self-play BPTT PPO training and 6-suite evaluation harness."""

from eval.harness import evaluate_checkpoints, format_eval_markdown, run_eval_suite
from eval.train import train_agent, train_self_play

__all__ = [
    "evaluate_checkpoints",
    "format_eval_markdown",
    "run_eval_suite",
    "train_agent",
    "train_self_play",
]
