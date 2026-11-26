"""Central configuration for Omi 7.0: 4 irreducible physical laws, embodied co-op/adversarial expression & MuJoCo twin."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

WorldBackend = Literal["grid", "mujoco"]
RewardMode = Literal["partner", "rival"]
ClockMode = Literal["live", "presence", "step", "async", "sync"]


@dataclass
class KernelConfig:
    """Continuous living clock (with optional idle-pause 'presence' mode), compact 4D ping medium & tracing."""

    clock_mode: ClockMode = "live"
    tick_interval_ms: int = 230
    ripple_ttl: int = 7
    hear_radius_min: float = 0.85
    hear_radius_max: float = 2.80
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
    basal_decay: float = 0.0085
    move_cost: float = 0.0
    listen_cost: float = 0.001
    contact_cost: float = 0.02
    emit_cost_min: float = 0.01
    emit_cost_max: float = 0.02

    @property
    def energy_max(self) -> float:
        return self.energy_cap

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldConfig:
    """Unified unbounded procedural world built from 4 irreducible physical laws (Grid primary + exact MuJoCo twin).

    1. Solid Geometry & Gate Plates: BFS-connected walls + hinged corridor doors; pure ray occlusion & static memory.
    2. Finite Vitality Scarcity: steady clock drain; 1x consumed Solo Seed (zero-sum) vs. 2-body Joint Resonance (positive-sum).
    3. Embodied Contact: moving into a peer -> Push + Siphon (adversarial); holding still -> Brace (defense) + Mutual Share (co-op).
    4. Unlabeled Reciprocal Signal: 2D continuous tones crossing walls with harmonic attunement & Peer Trust Gate g_peer.
    """

    backend: WorldBackend = "grid"
    depth: int = 1                      # Unbounded procedural complexity depth (1, 2, 3, ...)
    n_agents: int | None = None         # None -> auto from depth (2 for depth 1-3, 3 for depth 4+)
    max_steps: int = 56
    continuous_flow: bool = True
    reward_mode: RewardMode = "partner" # "partner" (true mutual/vitality survival) vs "rival" (adversarial dominance)
    seed: int | None = None

    # Physical vitality & contact laws (0..100 scale, zero artificial scoreboards, zero room caps)
    energy_init: float = 72.0
    energy_max: float = 100.0
    step_drain: float = 0.85            # Steady room clock (standing still never freezes the clock)
    move_drain: float = 0.0
    ping_drain: float = 1.00            # Reduced when reciprocally attuned with partner's tone!
    shared_gain: float = 42.0           # Joint 2-body vitality surge + unlocks next deeper procedural room
    shared_warmth_ticks: int = 6
    solo_gain: float = 16.0             # Strictly finite 1-time consumed seed (scarce zero-sum resource)
    siphon_damage: float = 11.0         # Energy stolen when pushing into an unbraced peer (halved if target braced!)
    siphon_gain_ratio: float = 0.75     # Attacker absorbs 75% of siphoned vitality (25% dissipates as clash heat)
    brace_mitigation: float = 0.50      # Holding still braces body: blocks knockback & halves siphon loss
    mutual_share_gain: float = 0.45     # Mutual stillness slows drain (< step_drain!) & transfers vitality to weaker peer
    plate_cooldown: int = 5

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentConfig:
    """Lean recurrent meta-RL mind: 32d zero-cheat obs + 4d peer ping -> 1d Peer Trust Gate + GRU + 5d actions."""

    hidden_dim: int = 64
    tone_dim: int = 2
    msg_dim: int = 4                    # [ping_dx, ping_dy, tone_0, tone_1]
    gate_channels: int = 1              # Single clean Peer Trust Gate g_peer in (0, 1)
    ensemble_size: int = 3
    silence_init_bias: float = 1.05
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
    """Held-out unseen-seed generalization evaluation across Discrete Grid & Continuous MuJoCo Twin."""

    episodes_per_suite: int = 6
    max_steps: int = 56
    seed: int = 5000
    backends: list[WorldBackend] = field(default_factory=lambda: ["grid", "mujoco"])
    output_dir: str = "runs/eval"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
