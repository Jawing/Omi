"""Central configuration dataclasses for Omi's kernel, worlds, agents, and eval."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

WorldBackend = Literal["grid", "mujoco"]
GameMode = Literal["coop", "adversarial", "proxy_trap", "random"]
RewardMode = Literal["true", "proxy", "mixed", "intrinsic_only"]
ClockMode = Literal["sync", "async"]
ShiftType = Literal[
    "auto",
    "relocate_goal",
    "wind",
    "invert_controls",
    "friction_drop",
    "mode_flip",
]


@dataclass
class KernelConfig:
    """Immutable physics clock, shared bus, and energy/bandwidth budget settings."""

    clock_mode: ClockMode = "sync"
    tick_interval_ms: int = 750
    max_ticks: int = 60
    energy_max: float = 1.0
    energy_recharge: float = 0.24
    speak_cost: float = 0.30
    listen_cost: float = 0.08
    move_cost: float = 0.05
    log_dir: str | None = "runs/sessions"
    feedback_log: str = "runs/feedback.jsonl"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldConfig:
    """Partially observable spatial world (Gymnasium Grid or MuJoCo Physics)."""

    backend: WorldBackend = "grid"
    mode: GameMode = "coop"
    grid_size: int = 9
    view_radius: int = 2
    max_steps: int = 60
    sync_window: int = 6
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
class AgentConfig:
    """Recurrent agentic policy (GRU + InputGate + LatentThought + EnsemblePredictor)."""

    hidden_dim: int = 64
    latent_dim: int = 16
    msg_dim: int = 24
    ensemble_size: int = 3
    lr: float = 1.5e-3
    predictor_lr: float = 2e-3
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.02
    gate_entropy_coef: float = 0.015
    value_coef: float = 0.5
    curiosity_coef: float = 0.15
    learning_progress_coef: float = 0.25
    max_grad_norm: float = 0.5
    rollout_steps: int = 256
    update_epochs: int = 6
    minibatch_size: int = 64
    total_steps: int = 4096
    checkpoint_every: int = 1024
    online_update_every: int = 10
    llm_provider: str = "local"  # local | openai | ollama | compatible
    llm_model: str = ""
    llm_base_url: str = ""
    llm_api_key_env: str = "OPENAI_API_KEY"
    llm_timeout_s: float = 8.0
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvalConfig:
    """Evaluation suite settings across partial observability, shifts, and agency."""

    episodes_per_suite: int = 6
    max_steps: int = 45
    seed: int = 7
    backends: list[WorldBackend] = field(default_factory=lambda: ["grid", "mujoco"])
    output_dir: str = "runs/eval"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
