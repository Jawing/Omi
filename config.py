"""Central configuration for Omi 10.0: transformable stone matter, 1 Energy Well, real neural weights + Causal Influence, ACCEL evolution & Glass-Box Soft Periwinkle UI."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

WorldBackend = Literal["grid", "mujoco"]
ClockMode = Literal["live", "presence", "step", "async", "sync"]


@dataclass
class KernelConfig:
    """Human-paced living clock (~480 ms/tick for You <-> Omi, brisker in Auto), continuous 4D acoustic bus & persistent memory."""

    clock_mode: ClockMode = "live"
    tick_interval_ms: int = 480         # Calm human reaction window (~2 ticks/s)
    auto_tick_interval_ms: int = 210    # Brisker pace when watching Agent <-> Agent
    ripple_ttl: int = 7
    hear_radius_min: float = 0.65       # Soft short tap -> local intimate reach
    hear_radius_max: float = 2.90       # Long deep hold -> crosses every stone wall across the full room
    carry_memory: bool = True           # SHAPER-style persistent cross-room GRU context for same peer!
    memory_decay: float = 0.85
    log_dir: str | None = "runs/sessions"
    feedback_log: str = "runs/feedback.jsonl"

    # Normalized vitality scalars for EnergyBudget accounting
    energy_cap: float = 1.0
    energy_init: float = 0.65
    energy_eq: float = 0.85             # Homeostatic target set-point E*
    energy_dissolve: float = 0.02
    energy_divide: float = 0.98
    energy_birth: float = 0.65
    basal_decay: float = 0.010
    move_cost: float = 0.0
    listen_cost: float = 0.001
    contact_cost: float = 0.02
    emit_cost_min: float = 0.0035
    emit_cost_max: float = 0.014

    @property
    def energy_max(self) -> float:
        return self.energy_cap

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldConfig:
    """Pure-physics transformable world (ZERO reward table, ZERO handcrafted doors/switches, ZERO fake echo bonus).

    3 Irreducible Physical Laws + 1 Living Resource + 1 Transformable Matter Primitive:
      1. Finite Vitality (0..100) & 1 Unified Energy Well:
         - Wait beside -> warms (+4 once); stand directly on top alone 3 ticks -> solitary drain (+10, drifts — scarcity).
         - Together (2+ awake bodies) -> Resonance Bloom (+40 each, softly opens seamless outer passage, drifts — abundance).
      2. Embodied Contact (Move vs. Still) & Dormant Revive:
         - Move into peer -> Push + Siphon (-12 / +9, 25% clash heat); Still -> Brace (halves loss), Mutual Share, or Revive dormant peer (-8 -> 10).
      3. Transformable Stone Matter & Stigmergic Trails (Embodied Niche Construction):
         - Walk into loose stone -> slides 1 tile (builds shelters, traps, or openings organically).
         - Shape adjacent tile -> Solidify empty floor (-6 life, gently weathers after untouched ticks) or Carve stone (-4 life, 0 refund).
         - Fading warmth trails + real neural acoustic pulse (cost & reach scale with intensity; valued by Causal Influence D_KL).
    """

    backend: WorldBackend = "grid"
    depth: int = 1                      # Organic space complexity scale (size 7..10, sparse loose stones)
    n_agents: int | None = None         # Explicit 2 or 3 bodies toggle (None -> 2 for depth 1-3, 3 for depth 4+)
    max_steps: int = 56
    continuous_flow: bool = True
    seed: int | None = None

    # Physical vitality constants in intuitive "Ticks of Life" (0..100 scale, zero world reward weights!)
    energy_init: float = 65.0           # Starts with 65 ticks of life (clear headroom below 85 set-point)
    energy_max: float = 100.0
    step_drain: float = 1.0             # 1 tick = 1 unit of life
    move_drain: float = 0.0
    ping_cost_min: float = 0.35         # Soft short tap cost (strictly physical breath, zero fake echo refund!)
    ping_cost_max: float = 1.40         # Full-room deep call cost (scales reach across stones!)
    ping_drain: float = 1.0             # Nominal pulse cost
    shared_gain: float = 40.0           # 2-body Energy Well Resonance Bloom (+40 each)
    shared_warmth_ticks: int = 6        # Warm window after 1st touch so partner can arrive to resonate
    well_warm_gain: float = 4.0         # Gentle first-touch warmth while waiting
    well_solo_ticks: int = 3            # Holding directly on Well alone for 3 ticks drains it selfishly (+10, drifts)
    solo_gain: float = 10.0             # Finite solitary drain bonus (+14 total with warm — scarcity vs +40 bloom!)
    siphon_damage: float = 12.0         # Vitality drained when pushing into an unbraced peer (halved if braced)
    siphon_gain_ratio: float = 0.75     # Attacker absorbs 75% (+9.0); 25% dissipates as clash heat
    brace_mitigation: float = 0.50      # Holding still blocks knockback & halves siphon loss (-6.0 / +4.5)
    mutual_share_gain: float = 0.50     # Mutual stillness eases drain (< step_drain!) & transfers vitality stronger -> weaker
    stone_solidify_cost: float = 6.0    # Vitality spent to solidify a stone tile beside you (0 energy refund!)
    stone_carve_cost: float = 4.0       # Vitality spent to carve an adjacent stone back into open floor (0 refund!)
    stone_weather_ticks: int = 48       # Untouched shaped stones gently weather away so spaces never clog permanently
    warmth_trail_ttl: int = 6           # Stigmergic fading warmth trace duration (ticks)
    plate_cooldown: int = 4             # Retained for config serialization back-compat

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentConfig:
    """Minimally general recurrent mind: 32d obs + 4d tone -> 1d g_peer + GRU + latent JEPA predictor + homeostatic drive."""

    hidden_dim: int = 64
    tone_dim: int = 2
    msg_dim: int = 4                    # [ping_dx, ping_dy, tone_0, tone_1]
    gate_channels: int = 1              # Single Peer Trust Gate g_peer in (0, 1)
    ensemble_size: int = 3              # Latent JEPA-style ensemble predicting next GRU state sg(h_{t+1})
    homeo_setpoint: float = 0.85        # Internal homeostatic equilibrium E* in [0, 1]
    homeo_scale: float = 4.0            # Drive-reduction scale: r = scale * (D(E_t) - D(E_{t+1}))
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
    trial_rooms: int = 3                # SHAPER-style multi-room trials with persistent GRU context per peer!
    pool_max: int = 12                  # Growing checkpoint pool for adversarial/general-sum self-play from 0
    pool_add_every: int = 512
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
