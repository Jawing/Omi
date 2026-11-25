"""Central configuration for Omi: unified continuous living spacetime, unlabeled waves & BPTT agency."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

WorldBackend = Literal["field", "mujoco"]
RewardMode = Literal["true", "proxy", "mixed", "intrinsic_only"]
ClockMode = Literal["sync", "async"]
ShiftType = Literal["auto", "wind", "invert_controls", "friction_drop", "scarcity_pulse"]


@dataclass
class KernelConfig:
    """Continuous-time clock, unlabeled wave field, balanced homeostasis & compact delta tracing."""

    clock_mode: ClockMode = "async"
    tick_interval_ms: int = 180   # Smooth living pulse (~5.5 Hz in live play; deterministic in Sync/train)
    ripple_ttl: int = 6           # Waves linger, expand, interfere & fade over 6 beats
    hear_radius_min: float = 0.45  # Local private whisper in normalized [-1, 1]^2 field
    hear_radius_max: float = 2.40  # Arena-wide call
    # Homeostatic energy economy: stillness restores near equilibrium; wide gates/waves spend real energy
    energy_max: float = 1.0
    basal_decay: float = 0.016
    rest_recovery: float = 0.022   # Quiet stillness gently stabilizes vitality
    move_cost: float = 0.014
    listen_cost: float = 0.018     # Cost at full permeability g = 1.0
    emit_cost_min: float = 0.025   # Whisper cost
    emit_cost_max: float = 0.095   # Wide wave cost
    carry_memory: bool = True
    memory_decay: float = 0.85     # Continuous living memory across epochs
    log_dir: str | None = "runs/sessions"
    feedback_log: str = "runs/feedback.jsonl"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldConfig:
    """Unified N-agent continuous spacetime field with adjustable ecological tension (0=Open .. 1=Scarcity/Fog).

    No pre-labeled game scripts or moralized outcomes — only physical matter & fields:
      - **Light motes:** small energy pockets absorbable by 1 body.
      - **Resonant wells:** dense structures that physically warm/open when 2+ bodies couple nearby.
      - **Static flickers:** high-novelty deceptive motes (appear under tension > 0) that drain vitality.
    """

    backend: WorldBackend = "field"
    n_agents: int = 2              # 2 (Pair: A, B) or 3 (Triad: A, B, C)
    tension: float = 0.45          # 0.0 = calm open field | 0.5 = balanced ecology | 1.0 = tight fog & scarcity
    n_light_motes: int = 3
    n_resonant_wells: int = 2
    n_static_traps: int = 1
    max_steps: int = 120           # Rollout/epoch horizon for training & eval (live play flows continuously!)
    continuous_flow: bool = True   # Never snap-reset live play unless requested
    seed: int | None = None
    reward_mode: RewardMode = "true"
    shift_step: int | None = None
    shift_type: ShiftType = "auto"
    # Natural physical energy & persistence magnitudes
    solo_mote_energy: float = 0.28
    solo_mote_reward: float = 0.55
    well_warm_reward: float = 0.12      # One-time per well charge cycle (unfarmable!)
    well_bloom_energy: float = 0.65
    well_bloom_reward: float = 2.60     # 2+ bodies resonating together unlock rich energy
    static_proxy_bonus: float = 0.50    # Deceptive novelty spike (proxy mode)
    static_true_drain: float = -0.25    # Real metabolic/persistence cost
    entropy_step_cost: float = -0.025   # Strictly exceeds max_intrinsic_per_tick -> zero stalling trap!
    partner_persona: str = "resonant"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentConfig:
    """Unboxed recurrent core: 3-ch Permeability Gate (peer0, peer1, field) + GRU + Continuous Wave."""

    hidden_dim: int = 64
    wave_dim: int = 4              # Unlabeled continuous wave signature w_t in [-1, 1]^4
    peer_slot_dim: int = 6         # Per-peer received slot: [w0, w1, w2, w3, rel_dx, rel_dy]
    peer_slots: int = 2            # Up to 2 peers (identical schema across N=2 & N=3!)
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
    # Strictly capped below |entropy_step_cost| -> curiosity aligns without noisy-TV farming!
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
    def msg_dim(self) -> int:
        return self.peer_slot_dim * self.peer_slots

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["msg_dim"] = self.msg_dim
        return d


@dataclass
class EvalConfig:
    """6-suite evaluation across Pair, Zero-Shot Triad, Deceptive Peer, Stillness, Shifts & Static-Trap."""

    episodes_per_suite: int = 4
    max_steps: int = 80
    seed: int = 7
    backends: list[WorldBackend] = field(default_factory=lambda: ["field", "mujoco"])
    output_dir: str = "runs/eval"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
