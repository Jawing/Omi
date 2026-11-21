"""Omi: Multi-agent RL & zero-context reflective conversational AI playground."""

from omi.config import DialogueConfig, EnvConfig, EvalConfig, RLConfig
from omi.debug import EventLogger, setup_logging

__version__ = "0.1.0"
__all__ = [
    "EnvConfig",
    "RLConfig",
    "DialogueConfig",
    "EvalConfig",
    "EventLogger",
    "setup_logging",
    "__version__",
]
