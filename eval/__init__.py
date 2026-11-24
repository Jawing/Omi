"""Training and 6-suite evaluation workflows for Omi."""

from eval.harness import evaluate_checkpoints, format_eval_markdown, run_eval_suite
from eval.train import train_agent

__all__ = ["train_agent", "run_eval_suite", "evaluate_checkpoints", "format_eval_markdown"]
