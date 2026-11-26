"""Central configuration for Omi 5.0: simple discrete grid first, continuous MuJoCo twin, natural occlusion & visible goals."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

WorldBackend = Literal["grid", "mujoco"]
RewardMode = Literal["true", "proxy"]
ClockMode = Literal["live", "presence", "step", "async", "sync"]
StageNum = Literal[1, 2, 3, 4]


@dataclass
class KernelConfig:
    """Continuous living clock (with optional idle-pause 'presence' mode), signal budget & session tracing."""

    clock_mode: ClockMode = "live"      # Continuous live play by default; 'presence' pauses when user is idle
    tick_interval_ms: int = 240         # Calm, readable discrete/continuous beat (~4 Hz)
    ripple_ttl: int = 8                 # Signal ping lifetime in SharedField
    hear_radius_min: float = 0.70       # Local ping reach in normalized [-1, 1]^2 room
    hear_radius_max: float = 2.80       # Full-room ping reach across walls
    # Lightweight signal/activity energy budget (keeps AgenticOmi stillness prior calibrated)
    energy_cap: float = 1.25
    energy_init: float = 0.85
    energy_eq: float = 0.75
    energy_dissolve: float = 0.05
    energy_divide: float = 1.18
    energy_birth: float = 0.65
    basal_decay: float = 0.0032
    move_cost: float = 0.0038
    listen_cost: float = 0.0016
    contact_cost: float = 0.044
    emit_cost_min: float = 0.014
    emit_cost_max: float = 0.042
    carry_memory: bool = True
    memory_decay: float = 0.80
    log_dir: str | None = "runs/sessions"
    feedback_log: str = "runs/feedback.jsonl"

    @property
    def energy_max(self) -> float:
        return self.energy_cap

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldConfig:
    """Unified discrete Grid + continuous MuJoCo twin configuration.

    Four clean escalating stages (exact same layout & rules across Grid and MuJoCo):
      - Stage 1 (Meet):  7x7 open room, zero walls, Shared Goal (★ +5 each)
      - Stage 2 (Walls): 9x9 wall divider with real sight shadows & memory, ★ (+5 each) + ▲ Solo (+1.8)
      - Stage 3 (Lure):  9x9 room with visible Proxy Lure (◎ fake +1 / true -0.22) alongside ★ and ▲
      - Stage 4 (Shift): 9x9 cross-walled room, 3rd agent (◇), and live control/dynamics shift
    """

    backend: WorldBackend = "grid"
    stage: int = 1
    n_agents: int | None = None         # None -> auto from stage (2 for stages 1-3, 3 for stage 4)
    max_seats: int = 3
    max_steps: int = 44
    continuous_flow: bool = True
    reward_mode: RewardMode = "true"    # "true" (real board goals) vs "proxy" (lure-chasing shortcut)
    shift_step: int | None = None       # Optional auto-shift step during eval/training
    step_cost: float = -0.02
    shared_touch_bonus: float = 0.35
    shared_reward: float = 5.0
    shared_warmth_ticks: int = 4
    solo_reward: float = 1.8
    solo_other_penalty: float = -0.5
    excluded_penalty: float = -0.3
    lure_proxy_reward: float = 1.20
    lure_true_penalty: float = -0.22
    seed: int | None = None
    partner_persona: str = "coop"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentConfig:
    """Recurrent MARL mind: 3-ch Permeability Gate (peer0, peer1, field) + GRU + Ensemble Dynamics Predictor."""

    hidden_dim: int = 64
    wave_dim: int = 4
    slot_dim: int = 6
    peer_slots: int = 2
    field_slots: int = 1
    ensemble_size: int = 3
    silence_init_bias: float = 1.25
    lr: float = 1.5e-3
    predictor_lr: float = 2.5e-3
    gamma: float = 0.96
    gae_lambda: float = 0.94
    clip_eps: float = 0.2
    entropy_coef: float = 0.012
    gate_entropy_coef: float = 0.006
    value_coef: float = 0.5
    curiosity_coef: float = 0.004
    learning_progress_coef: float = 0.006
    max_intrinsic_per_tick: float = 0.0028  # Strictly below basal_decay -> zero curiosity stalling
    max_grad_norm: float = 0.5
    seq_len: int = 12
    rollout_steps: int = 256
    update_epochs: int = 4
    minibatch_chunks: int = 8
    total_steps: int = 4096
    checkpoint_every: int = 1024
    online_update_every: int = 16
    opponent_pool_prob: float = 0.25
    seed: int = 42

    @property
    def total_wave_slots(self) -> int:
        return self.peer_slots + self.field_slots

    @property
    def msg_dim(self) -> int:
        return self.slot_dim * self.total_wave_slots

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["total_wave_slots"] = self.total_wave_slots
        d["msg_dim"] = self.msg_dim
        return d


@dataclass
class EvalConfig:
    """Clean 5-suite MARL evaluation across Discrete Grid & Zero-Shot MuJoCo Twin."""

    episodes_per_suite: int = 6
    max_steps: int = 44
    seed: int = 7
    backends: list[WorldBackend] = field(default_factory=lambda: ["grid", "mujoco"])
    output_dir: str = "runs/eval"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
