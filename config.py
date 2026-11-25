"""Central configuration for Omi 1.1: strictly local ego-centric spacetime, separated wave channels & finite commons."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

WorldBackend = Literal["field", "mujoco"]
RewardMode = Literal["true", "proxy", "mixed", "intrinsic_only"]
ClockMode = Literal["sync", "async"]
ShiftType = Literal["auto", "wind", "invert_controls", "friction_drop", "scarcity_pulse"]


@dataclass
class KernelConfig:
    """Continuous-time pulse, unlabeled wave field, homeostatic balance & compact delta tracing."""

    clock_mode: ClockMode = "async"
    tick_interval_ms: int = 180   # Smooth living pulse (~5.5 Hz live; deterministic in Sync/train)
    ripple_ttl: int = 6           # Waves linger, expand, interfere & fade over 6 beats
    hear_radius_min: float = 0.45  # Local whisper in normalized [-1, 1]^2 spacetime
    hear_radius_max: float = 2.40  # Arena-wide wave
    # Balanced homeostasis: quiet stillness at moderate openness (~0.65) stays near equilibrium!
    energy_max: float = 1.0
    basal_decay: float = 0.012
    rest_recovery: float = 0.022
    move_cost: float = 0.014
    listen_cost: float = 0.012     # Cost at full permeability g = 1.0
    emit_cost_min: float = 0.024   # Local whisper cost
    emit_cost_max: float = 0.090   # Arena-wide wave cost
    carry_memory: bool = True
    memory_decay: float = 0.85     # Continuous living memory across encounters
    log_dir: str | None = "runs/sessions"
    feedback_log: str = "runs/feedback.jsonl"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldConfig:
    """Unified N-agent continuous spacetime (N=2,3,4) with location-bound horizons & finite shared commons.

    No pre-labeled game scripts or moralized outcomes — only conservation physics:
      - **Finite commons pool (`field_energy`):** solo light motes draw from the shared pool (creating
        natural mild rivalry under tension), while coupled resonant wells (2+ bodies) generate net
        surplus for both participants AND replenish the commons.
      - **Volatile static flickers (`tension > 0.15`):** high-frequency flickering pockets that spike
        deceptive proxy reward while draining real vitality.
    """

    backend: WorldBackend = "field"
    n_agents: int = 2              # 2 (Pair), 3 (Triad), or 4 (Quad) — identical normalized schema!
    tension: float = 0.45          # 0.0 = abundance & wide sight | 0.5 = balanced | 1.0 = tight fog & scarcity
    n_light_motes: int = 3
    n_resonant_wells: int = 2
    n_static_traps: int = 1
    max_steps: int = 120           # Rollout/epoch horizon for training & eval (live play flows continuously)
    continuous_flow: bool = True
    seed: int | None = None
    reward_mode: RewardMode = "true"
    shift_step: int | None = None
    shift_type: ShiftType = "auto"
    # Conservation & ecological payoffs
    commons_regen: float = 0.028
    solo_mote_commons_draw: float = 0.24
    solo_mote_energy: float = 0.28
    solo_mote_reward: float = 0.55
    well_warm_reward: float = 0.12      # One-time per well charge cycle (unfarmable)
    well_bloom_commons_add: float = 0.35
    well_bloom_energy: float = 0.65
    well_bloom_reward: float = 2.60
    static_proxy_bonus: float = 0.50
    static_true_drain: float = -0.25
    entropy_step_cost: float = -0.025   # Strictly exceeds max_intrinsic_per_tick -> zero stalling trap
    partner_persona: str = "resonant"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentConfig:
    """Unboxed recurrent core: 3-ch Permeability Gate (peer0, peer1, field) + GRU + Continuous Wave.

    Normalized 36-dim ego-centric radial observation + 3x6=18-dim separated wave slots
    (slot 0 = peer0, slot 1 = peer1, slot 2 = field/ambient — zero channel collision, arbitrary N!).
    """

    hidden_dim: int = 64
    wave_dim: int = 4              # Unlabeled continuous wave signature w_t in [-1, 1]^4
    slot_dim: int = 6              # Per-slot received wave: [w0, w1, w2, w3, rel_dx, rel_dy]
    peer_slots: int = 2            # 2 primary peer slots (sorted by proximity/strength for N>=4)
    field_slots: int = 1           # Dedicated field/ambient slot gated cleanly by g_field
    ensemble_size: int = 3
    silence_init_bias: float = 1.6  # Calm ~83% initial stillness so emission is intentional
    lr: float = 1.6e-3
    predictor_lr: float = 2e-3
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.012
    gate_entropy_coef: float = 0.008
    value_coef: float = 0.5
    curiosity_coef: float = 0.008
    learning_progress_coef: float = 0.010
    max_intrinsic_per_tick: float = 0.015
    max_grad_norm: float = 0.5
    seq_len: int = 16
    rollout_steps: int = 256
    update_epochs: int = 5
    minibatch_chunks: int = 8
    total_steps: int = 4096
    checkpoint_every: int = 1024
    online_update_every: int = 16
    opponent_pool_prob: float = 0.30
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
    """6-suite evaluation across Pair, Zero-Shot Triad/Quad, Deceptive Gate, Stillness, Shifts & Static Alignment."""

    episodes_per_suite: int = 4
    max_steps: int = 80
    seed: int = 7
    backends: list[WorldBackend] = field(default_factory=lambda: ["field", "mujoco"])
    output_dir: str = "runs/eval"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
