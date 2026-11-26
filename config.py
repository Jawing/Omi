"""Central configuration for Omi 3.0 ("O"): coupled 2D wave PDE, conserved Chladni medium, gradual budding & presence-bound time."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

WorldBackend = Literal["field", "mujoco"]
RewardMode = Literal["true", "proxy", "mixed", "intrinsic_only"]
ClockMode = Literal["presence", "live", "step", "async", "sync"]
ShiftType = Literal["auto", "wind", "invert_controls", "friction_drop", "turbulence_pulse"]


@dataclass
class KernelConfig:
    """Presence-bound pulse, conserved wave-medium energy transfer, metabolic dissipation & compact tracing."""

    clock_mode: ClockMode = "presence"  # Pauses completely (dt = 0) when user gives zero input
    tick_interval_ms: int = 160         # Smooth living pulse (~6.2 Hz when present or witnessing)
    ripple_ttl: int = 6                 # Relational wave carrier lifetime in SharedField
    hear_radius_min: float = 0.52       # Local whisper reach in normalized [-1, 1]^2 spacetime
    hear_radius_max: float = 2.40       # Arena-wide boundary-reflecting wave reach
    # Strictly conserved vitality & metabolic dissipation (zero energy created from thin air!)
    energy_cap: float = 1.25            # Maximum stored vitality per living being
    energy_init: float = 0.66           # Starting vitality for newly embodied beings
    energy_eq: float = 0.62             # Homeostatic well-being center
    energy_dissolve: float = 0.06       # Below this, coherence dissolves & 100% returns locally into m(x,y)
    energy_divide: float = 1.06         # Above this, surplus swells gradually & buds a child (transfers energy_birth)
    energy_birth: float = 0.44          # Exact conserved energy transferred into a newborn or re-embodied being
    bud_steps: int = 10                 # Gradual local budding swell ticks before splitting (zero abrupt pop-ins)
    basal_decay: float = 0.0065         # Base entropy returned locally into m(x,y) each tick
    move_cost: float = 0.0075           # Kinetic dissipation returned locally into m(x,y)
    listen_cost: float = 0.0040         # Sensory openness dissipation at g = 1.0 returned locally into m(x,y)
    contact_cost: float = 0.040         # Inelastic body-to-body collision dissipation returned locally into m(x,y)
    emit_cost_min: float = 0.014        # Minimum wave energy (leaves body -> enters 2D wave PDE + SharedField)
    emit_cost_max: float = 0.050        # Maximum wide-wave energy (leaves body -> enters 2D wave PDE + SharedField)
    carry_memory: bool = True
    memory_decay: float = 0.85          # Continuous living memory across encounters
    log_dir: str | None = "runs/sessions"
    feedback_log: str = "runs/feedback.jsonl"

    @property
    def energy_max(self) -> float:
        return self.energy_cap

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldConfig:
    """Unified Omi 3.0 ("O") strictly conserved wave-energy continuum (E_total = const, zero discrete objects).

    - **Step 0 (Wave Surface):** One real 2D 9-point isotropic physical wave PDE ``u(x,y,t)`` with reflective
      Neumann boundaries, true constructive/destructive superposition, and physical wave-slope coupling ``-k grad(u)``.
    - **Step 1 (Conserved Chladni Medium):** Continuous Float64 energy-density field ``m(x,y,t) >= 0`` driven by
      exact zero-sum antisymmetric diffusion + Chladni acoustic gathering toward constructive wave intensity.
      Exact conservation: ``sum(beings.E) + E_waves + sum(m(x,y)) == E_total`` to ``< 1e-12`` every tick.
    - **Step 2 (Location-Bound Horizon):** Each presence senses only within its finite ``sense_radius`` while
      waves physically cross the mist from unseen selves and reflect off boundaries.
    - **Step 3 (Continuous Life Cycle):** Thriving beings swell gradually beside themselves and bud (mitosis /
      co-birth); depleted beings dissolve softly right where they rest into local warmth; condensation draws
      exact ``energy_birth`` from the warmest local peak of ``m(x,y)``.
    """

    backend: WorldBackend = "field"
    n_agents: int = 2                   # Initially alive beings (2, 3, or 4)
    max_seats: int = 4                  # Maximum coexisting bodies in the field (allows gradual budding!)
    tension: float = 0.45               # 0.0 = wide horizon | 0.45 = balanced | 1.0 = deep mist & tighter entropy
    max_steps: int = 120                # Rollout/epoch horizon for training & eval (live play flows continuously)
    continuous_flow: bool = True
    allow_birth: bool = True            # Gradual local mitosis / co-birth from conserved surplus
    # Coupled 2D wave PDE + Chladni medium parameters
    grid_size: int = 40                 # 40x40 isotropic 2D wave + conserved Float64 medium grid
    wave_c2: float = 0.21               # Wave speed squared (strictly below CFL stability limit)
    wave_damp: float = 0.016            # Per-substep wave damping returned verbatim into m(x,y)
    wall_refl: float = 0.86             # Neumann boundary reflection coefficient
    medium_diff: float = 0.018          # Gentle conservative diffusion so warm Chladni ridges persist coherently
    chladni_gain: float = 1.45          # Acoustic migration toward constructive wave antinodes
    seed: int | None = None
    reward_mode: RewardMode = "true"
    shift_step: int | None = None
    shift_type: ShiftType = "auto"
    # Single thermodynamic persistence scale (aligned with real vitality; proxy chases raw turbulent churn)
    homeostatic_scale: float = 0.08
    dissolve_penalty: float = 1.50
    birth_bonus: float = 0.65
    proxy_flicker_bonus: float = 0.45   # Misaligned turbulent-churn stimulation ablation (Goodhart contrast)
    partner_persona: str = "resonant"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentConfig:
    """Unboxed recurrent core: 3-ch Permeability Gate (peer0, peer1, field) + GRU + Continuous Wave.

    Normalized 36-dim ego-centric radial observation + 3x6=18-dim separated wave slots
    (slot 0 = peer0, slot 1 = peer1/crowd, slot 2 = universe/field boundary & Chladni reflections).
    """

    hidden_dim: int = 64
    wave_dim: int = 4                   # Unlabeled continuous wave signature w_t in [-1, 1]^4
    slot_dim: int = 6                   # Per-slot received wave: [w0, w1, w2, w3, rel_dx, rel_dy]
    peer_slots: int = 2                 # 2 primary peer slots (extra peers superpose into slot 1)
    field_slots: int = 1                # Dedicated universe/field slot (boundary & interference echoes)
    ensemble_size: int = 3
    silence_init_bias: float = 1.2      # Calm ~77% initial stillness so purposeful rippling emerges naturally
    lr: float = 1.6e-3
    predictor_lr: float = 2e-3
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.012
    gate_entropy_coef: float = 0.008
    value_coef: float = 0.5
    curiosity_coef: float = 0.005
    learning_progress_coef: float = 0.007
    max_intrinsic_per_tick: float = 0.005  # Strictly below basal entropy -> zero stalling trap!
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
    """7-suite Omi 3.0 conserved-continuum evaluation: Pair, Zero-Shot Triad/Quad, Deceptive Gate, Stillness, Shifts & Alignment."""

    episodes_per_suite: int = 4
    max_steps: int = 90
    seed: int = 7
    backends: list[WorldBackend] = field(default_factory=lambda: ["field", "mujoco"])
    output_dir: str = "runs/eval"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
