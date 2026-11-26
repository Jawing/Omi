"""Central configuration for Omi: minimal conserved MARL room (2D wave PDE, stone & body sight shadows, trials & MuJoCo)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

WorldBackend = Literal["field", "mujoco"]
RewardMode = Literal["true", "proxy", "mixed", "intrinsic_only"]
ClockMode = Literal["presence", "live", "step", "async", "sync"]
ShiftType = Literal["auto", "wind", "invert_controls", "friction_drop"]
TrialName = Literal["shadow", "shift", "proxy", "open"]


@dataclass
class KernelConfig:
    """Continuous living clock (with optional idle-pause 'presence' mode), conserved vitality & compact tracing."""

    clock_mode: ClockMode = "live"      # Continuous live play by default; set 'presence' to pause when user is idle
    tick_interval_ms: int = 120         # Calm living rhythm (~8 Hz)
    ripple_ttl: int = 8                 # Relational wave carrier lifetime in SharedField
    hear_radius_min: float = 0.62       # Local whisper reach in normalized [-1, 1]^2 room
    hear_radius_max: float = 2.40       # Room-wide acoustic ripple reach across shadows
    # Strictly conserved vitality & dissipation (zero energy created from thin air)
    energy_cap: float = 1.25            # Maximum stored vitality per being
    energy_init: float = 0.72           # Starting vitality for embodied beings
    energy_eq: float = 0.65             # Homeostatic well-being reference
    energy_dissolve: float = 0.05       # Floor below which coherence empties back into the room
    energy_divide: float = 1.18         # Legacy compatibility threshold (optional surplus)
    energy_birth: float = 0.56          # Exact conserved energy drawn from room when a 3rd other condenses
    basal_decay: float = 0.0032         # Base metabolic return into local m(x,y)
    move_cost: float = 0.0038           # Kinetic return into local m(x,y)
    listen_cost: float = 0.0016         # Sensory openness return into local m(x,y)
    contact_cost: float = 0.044         # Inelastic body-to-body collision heat radiated broadly into m(x,y)
    emit_cost_min: float = 0.014        # Minimum acoustic ripple energy (leaves body -> 2D wave PDE + SharedField)
    emit_cost_max: float = 0.042        # Maximum wide-ripple energy
    carry_memory: bool = True
    memory_decay: float = 0.85          # Continuous recurrent memory across encounters
    log_dir: str | None = "runs/sessions"
    feedback_log: str = "runs/feedback.jsonl"

    @property
    def energy_max(self) -> float:
        return self.energy_cap

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldConfig:
    """Minimal conserved MARL room shared identically across LivingFieldWorld & MuJoCoFieldWorld.

    Four primitives only:
      1. Finite conserved room energy: ``sum(beings) + E_waves + sum(m(x,y)) == E_total`` (``< 1e-13``).
      2. 2D 9-point isotropic wave PDE with reflective solid stones (waves bend around corners).
      3. True geometric line-of-sight occlusion behind both solid stones AND other agents' bodies.
      4. Three minimal MARL trials (``shadow``, ``shift``, ``proxy``) + free ``open`` room.
    """

    backend: WorldBackend = "field"
    trial: TrialName = "shadow"         # "shadow" | "shift" | "proxy" | "open"
    n_agents: int = 2                   # Initially alive beings (2, 3, or 4)
    max_seats: int = 4                  # Maximum coexisting seats (A, B, C, D)
    tension: float = 0.45               # Controls horizon tightness & ambient drift
    max_steps: int = 90                 # Evaluation/training horizon (live play flows continuously)
    continuous_flow: bool = True
    # Coupled 2D wave PDE + conserved warmth grid
    grid_size: int = 36                 # 36x36 isotropic 2D wave + Float64 conserved room warmth
    wave_c2: float = 0.21               # Wave speed squared (strictly CFL stable)
    wave_damp: float = 0.014            # Per-substep wave damping returned verbatim into m(x,y)
    wall_refl: float = 0.90             # Neumann wall & solid-stone reflection coefficient
    medium_diff: float = 0.016          # Zero-sum antisymmetric warmth diffusion across open faces
    seed: int | None = None
    reward_mode: RewardMode = "true"    # "true" (vitality) vs "proxy" (proximity + chatter Goodhart shortcut)
    shift_step: int | None = None
    shift_type: ShiftType = "auto"
    homeostatic_scale: float = 0.10
    dissolve_penalty: float = 1.40
    partner_persona: str = "resonant"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentConfig:
    """Recurrent MARL mind: 3-ch Permeability Gate (peer0, peer1, field) + GRU + Ensemble Dynamics Predictor."""

    hidden_dim: int = 64
    wave_dim: int = 4                   # Unlabeled continuous wave signature w_t in [-1, 1]^4
    slot_dim: int = 6                   # Per-slot received wave: [w0, w1, w2, w3, rel_dx, rel_dy]
    peer_slots: int = 2                 # 2 primary peer slots (extra peers superpose into slot 1)
    field_slots: int = 1                # Dedicated field/echo slot (stone/wall wave echoes)
    ensemble_size: int = 3              # Forward-dynamics ensemble driving epistemic surprise & reflection
    silence_init_bias: float = 1.25     # Calm ~78% initial stillness so ripples are purposeful
    lr: float = 1.6e-3
    predictor_lr: float = 2e-3
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.012
    gate_entropy_coef: float = 0.008
    value_coef: float = 0.5
    curiosity_coef: float = 0.004
    learning_progress_coef: float = 0.006
    max_intrinsic_per_tick: float = 0.0028  # Strictly below basal_decay (0.0032) -> zero stalling trap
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
    """Minimal 6-suite MARL evaluation across Field & MuJoCo: Shadow, Triad, Deceptive Gate, Shift, Proxy Hack & Wave Diag."""

    episodes_per_suite: int = 4
    max_steps: int = 90
    seed: int = 7
    backends: list[WorldBackend] = field(default_factory=lambda: ["field", "mujoco"])
    output_dir: str = "runs/eval"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
