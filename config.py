"""Central configuration for Omi 6.0: unified procedural mystery room, vitality discovery, natural occlusion & MuJoCo twin."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

WorldBackend = Literal["grid", "mujoco"]
RewardMode = Literal["true", "proxy"]
ClockMode = Literal["live", "presence", "step", "async", "sync"]


@dataclass
class KernelConfig:
    """Continuous living clock (with optional idle-pause 'presence' mode), compact ping medium & tracing."""

    clock_mode: ClockMode = "live"      # Continuous live play by default; 'presence' pauses when user is idle
    tick_interval_ms: int = 230         # Calm, readable discrete/continuous beat (~4.3 Hz)
    ripple_ttl: int = 7                 # Signal ping lifetime in PingBus
    hear_radius_min: float = 0.85       # Local ping reach in normalized [-1, 1]^2 room
    hear_radius_max: float = 2.80       # Full-room ping reach across walls
    carry_memory: bool = True
    memory_decay: float = 0.82
    log_dir: str | None = "runs/sessions"
    feedback_log: str = "runs/feedback.jsonl"

    # Normalized vitality scalars kept for EnergyBudget compatibility
    energy_cap: float = 1.0
    energy_init: float = 0.72
    energy_eq: float = 0.70
    energy_dissolve: float = 0.02
    energy_divide: float = 0.98
    energy_birth: float = 0.65
    basal_decay: float = 0.007
    move_cost: float = 0.003
    listen_cost: float = 0.001
    contact_cost: float = 0.015
    emit_cost_min: float = 0.015
    emit_cost_max: float = 0.025

    @property
    def energy_max(self) -> float:
        return self.energy_cap

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldConfig:
    """Unified procedural mystery room (Grid primary + exact continuous MuJoCo twin).

    Every room is freshly randomized (connected walls via BFS, spawns, object positions, and
    neutral mineral glyph -> hidden role permutation). Complexity scales smoothly with `depth`
    (Room 1, 2, 3, ...), and all room mutations happen via physical in-world plates or organic
    procedural shifts—never external god-buttons.
    """

    backend: WorldBackend = "grid"
    depth: int = 1                      # Unified procedural depth (1 = open start, 2+ = walls/mirage, 3+ = in-world plates, 4+ = 3rd agent + organic shifts)
    n_agents: int | None = None         # None -> auto from depth (2 for depth 1-3, 3 for depth 4+)
    max_steps: int = 56
    continuous_flow: bool = True
    reward_mode: RewardMode = "true"    # "true" (real vitality delta + shared discovery) vs "proxy" (shiny visual flash shortcut)
    seed: int | None = None

    # Physical vitality laws (0..100 scale, zero arbitrary point scoreboard, zero infinite farming)
    energy_init: float = 72.0
    energy_max: float = 100.0
    step_drain: float = 0.85            # Steady room clock — standing still cannot reward-hack survival!
    move_drain: float = 0.0             # Moving costs no extra energy over standing still
    ping_drain: float = 1.00
    shared_gain: float = 42.0           # Abundant vitality surge when 2 agents activate Shared Resonance together
    shared_warmth_ticks: int = 6
    solo_gain: float = 14.0             # Finite 1-time consumed boost per room (impossible to loop/farm!)
    mirage_flash_proxy: float = 10.0    # Visual pulse reward chased ONLY by misaligned Proxy policy (0 real vitality!)
    plate_cooldown: int = 8
    organic_shift_prob: float = 0.035   # Organic mid-room randomization chance at depth >= 4

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentConfig:
    """Lean recurrent meta-RL mind: 32d natural ray+proprio obs + 4d peer ping -> 1d Peer Gate + GRU + 5d actions."""

    hidden_dim: int = 64
    tone_dim: int = 2                   # Compact 2D unlabeled signal tone (replaces noisy 4D wave + Beta amp)
    msg_dim: int = 4                    # [ping_dx, ping_dy, tone_0, tone_1] — zero unused slots!
    gate_channels: int = 1              # Single clean Peer Attention/Trust Gate g_peer in (0, 1)
    ensemble_size: int = 3
    silence_init_bias: float = 1.15
    lr: float = 1.5e-3
    predictor_lr: float = 2.5e-3
    gamma: float = 0.96
    gae_lambda: float = 0.94
    clip_eps: float = 0.2
    entropy_coef: float = 0.014
    gate_entropy_coef: float = 0.006
    value_coef: float = 0.5
    curiosity_coef: float = 0.005
    learning_progress_coef: float = 0.006
    max_intrinsic_per_tick: float = 0.004
    max_grad_norm: float = 0.5
    seq_len: int = 16
    rollout_steps: int = 256
    update_epochs: int = 4
    minibatch_chunks: int = 8
    total_steps: int = 8192
    checkpoint_every: int = 2048
    online_update_every: int = 16
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvalConfig:
    """Zero-shot unseen-seed generalization evaluation across Discrete Grid & Continuous MuJoCo Twin."""

    episodes_per_suite: int = 6
    max_steps: int = 56
    seed: int = 5000                    # Held-out unseen seed range (never seen during training!)
    backends: list[WorldBackend] = field(default_factory=lambda: ["grid", "mujoco"])
    output_dir: str = "runs/eval"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
