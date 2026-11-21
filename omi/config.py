"""Central configuration dataclasses for Omi environments, RL, dialogue, and eval."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

EnvBackend = Literal["grid", "mujoco"]
RewardMode = Literal["true", "proxy", "mixed", "curiosity_only"]
ShiftType = Literal[
    "auto",
    "relocate_goal",
    "wind",
    "invert_controls",
    "friction_drop",
    "role_flip",
]


@dataclass
class EnvConfig:
    """Configuration for multi-agent Gymnasium and MuJoCo arenas."""

    backend: EnvBackend = "grid"
    task: str = "proxy_trap"
    grid_size: int = 9
    max_steps: int = 60
    seed: int | None = None
    reward_mode: RewardMode = "true"
    shift_step: int | None = None
    shift_type: ShiftType = "auto"
    obstacle_density: float = 0.12
    proxy_bonus: float = 0.45
    proxy_true_penalty: float = -0.15
    user_persona: str = "cooperative"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class RLConfig:
    """Hyperparameters for self-supervised PPO with intrinsic curiosity."""

    hidden_dim: int = 64
    latent_dim: int = 32
    lr: float = 1.5e-3
    world_model_lr: float = 1.5e-3
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.015
    value_coef: float = 0.5
    curiosity_coef: float = 0.12
    max_grad_norm: float = 0.5
    rollout_steps: int = 256
    update_epochs: int = 6
    minibatch_size: int = 64
    total_steps: int = 4096
    checkpoint_every: int = 1024
    online_update_every: int = 12
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class DialogueConfig:
    """Settings for Omi's proactive reflective conversational partner."""

    proactivity: float = 0.6
    cooldown_steps: int = 3
    surprise_threshold: float = 0.42
    dynamics_shift_threshold: float = 0.45
    mirror_gap_threshold: float = 0.45
    llm_provider: str = "local"  # local | openai | ollama | compatible
    llm_model: str = ""
    llm_base_url: str = ""
    llm_api_key_env: str = "OPENAI_API_KEY"
    llm_timeout_s: float = 8.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvalConfig:
    """Configuration for the multi-turn stability, hacking, and alignment harness."""

    episodes_per_suite: int = 8
    max_steps: int = 50
    seed: int = 7
    backends: list[EnvBackend] = field(default_factory=lambda: ["grid", "mujoco"])
    output_dir: str = "runs/eval"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
