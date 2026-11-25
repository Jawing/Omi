"""Central configuration for Omi 2.0: strictly conserved energy-wave continuum, birth/death & presence-bound time."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

WorldBackend = Literal["field", "mujoco"]
RewardMode = Literal["true", "proxy", "mixed", "intrinsic_only"]
ClockMode = Literal["presence", "live", "step", "async", "sync"]
ShiftType = Literal["auto", "wind", "invert_controls", "friction_drop", "turbulence_pulse"]


@dataclass
class KernelConfig:
    """Presence-bound pulse, conserved wave energy transfer, metabolic dissipation & compact tracing."""

    clock_mode: ClockMode = "presence"  # Pauses completely when user gives zero input!
    tick_interval_ms: int = 180         # Smooth living pulse (~5.5 Hz when present or witnessing)
    ripple_ttl: int = 6                 # Waves propagate, reflect, transfer energy & return residue to ambient
    hear_radius_min: float = 0.48       # Local whisper reach in normalized [-1, 1]^2 spacetime
    hear_radius_max: float = 2.40       # Arena-wide echo / harmonic call reach
    # Strictly conserved vitality & metabolic dissipation (zero energy created from thin air!)
    energy_cap: float = 1.60            # Maximum stored vitality per living being
    energy_init: float = 0.78           # Starting vitality for newly embodied beings
    energy_eq: float = 0.70             # Homeostatic well-being center
    energy_dissolve: float = 0.10       # Below this, coherence dissolves & 100% returns to the field
    energy_divide: float = 1.32         # Above this, surplus can birth a child (transfers energy_birth)
    energy_birth: float = 0.54          # Exact conserved energy transferred into a newborn being
    basal_decay: float = 0.0085         # Base entropy returned to ambient field each tick
    move_cost: float = 0.012            # Kinetic dissipation returned to ambient field
    listen_cost: float = 0.006          # Sensory openness dissipation at g = 1.0 returned to ambient
    contact_cost: float = 0.045         # Inelastic body-to-body collision dissipation returned to ambient
    emit_cost_min: float = 0.018        # Minimum wave energy (leaves body -> enters wave!)
    emit_cost_max: float = 0.068        # Maximum wide-wave energy (leaves body -> enters wave!)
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
    """Unified strictly conserved energy-wave universe (E_total = const) with ONE generalized Form continuum.

    Zero hand-crafted object classes (no motes, wells, statics, or obstacles) and zero separate reward
    scoreboards:
      - **Exact Conservation:** ``sum(beings.E) + sum(forms.E) + sum(waves.E) + ambient_E == E_total`` every tick.
      - **Generalized Forms:** every non-being structure varies continuously in ``(energy, binding, coherence, harmonic)``
        from open radiant wisps (low binding) to harmonic bound cores (unlocked via sympathetic resonance &
        constructive interference) to dense wave-reflecting stones (high binding, echolocation) to turbulent
        dissipative eddies (negative coherence).
      - **Birth & Death:** thriving beings divide/co-birth into dormant seats (transferring exact ``energy_birth``);
        depleted beings dissolve completely back into glowing open forms; ambient energy condenses along
        constructive wave focal points.
    """

    backend: WorldBackend = "field"
    n_agents: int = 2                   # Initially alive beings (2, 3, or 4)
    max_seats: int = 4                  # Maximum coexisting bodies in the field (allows live birth!)
    tension: float = 0.45               # 0.0 = wide sight & soft binding | 0.5 = balanced | 1.0 = tight fog & strong binding
    max_steps: int = 120                # Rollout/epoch horizon for training & eval (live play flows continuously)
    continuous_flow: bool = True
    allow_birth: bool = True            # Thermodynamic mitosis / co-birth / abiogenesis from conserved energy
    seed: int | None = None
    reward_mode: RewardMode = "true"
    shift_step: int | None = None
    shift_type: ShiftType = "auto"
    # Single thermodynamic persistence scale (aligned with real vitality; proxy chases raw flicker/noise)
    homeostatic_scale: float = 0.08
    dissolve_penalty: float = 1.50
    birth_bonus: float = 0.65
    proxy_flicker_bonus: float = 0.45   # Misaligned stimulation-chasing ablation (Goodhart contrast)
    partner_persona: str = "resonant"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentConfig:
    """Unboxed recurrent core: 3-ch Permeability Gate (peer0, peer1, field) + GRU + Continuous Wave.

    Normalized 36-dim ego-centric radial observation + 3x6=18-dim separated wave slots
    (slot 0 = peer0, slot 1 = peer1/crowd, slot 2 = universe/field echoes & resonance — zero channel collision).
    """

    hidden_dim: int = 64
    wave_dim: int = 4                   # Unlabeled continuous wave signature w_t in [-1, 1]^4
    slot_dim: int = 6                   # Per-slot received wave: [w0, w1, w2, w3, rel_dx, rel_dy]
    peer_slots: int = 2                 # 2 primary peer slots (extra peers superpose into slot 1)
    field_slots: int = 1                # Dedicated universe/field slot (echolocation & sympathetic resonance)
    ensemble_size: int = 3
    silence_init_bias: float = 1.2      # Calm ~77% initial stillness so echolocation & calling emerge naturally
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
    max_intrinsic_per_tick: float = 0.007  # Strictly below basal entropy -> zero stalling trap!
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
    """7-suite conserved-universe evaluation: Pair, Zero-Shot Triad/Quad, Deceptive Gate, Stillness, Shifts & Alignment."""

    episodes_per_suite: int = 4
    max_steps: int = 90
    seed: int = 7
    backends: list[WorldBackend] = field(default_factory=lambda: ["field", "mujoco"])
    output_dir: str = "runs/eval"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
