"""Central configuration for Omi v5: symmetric vocal tract, per-peer attention gate, balanced spacetime."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

WorldBackend = Literal["grid", "mujoco"]
RewardMode = Literal["true", "proxy", "mixed", "intrinsic_only"]
ClockMode = Literal["sync", "async"]
ShiftType = Literal[
    "auto",
    "relocate_goal",
    "wind",
    "invert_controls",
    "friction_drop",
    "swap_vault_info",
]


@dataclass
class KernelConfig:
    """Clock, continuous-radius acoustic field, balanced energy reserve & compact delta tracing."""

    clock_mode: ClockMode = "sync"
    tick_interval_ms: int = 650
    max_ticks: int = 60
    ripple_ttl: int = 3
    # Loudness a in [0, 1] interpolates whisper -> map-wide shout (no deaf spawns!)
    hear_radius_min_grid: float = 3.0
    hear_radius_max_grid: float = 9.5
    hear_radius_min_mujoco: float = 1.8
    hear_radius_max_mujoco: float = 5.2
    # Balanced metabolic economy: wide-open gate + move slightly drains (-0.01/tick),
    # rewarding selective attention & deliberate silence to afford loud shouts.
    energy_max: float = 1.0
    energy_recharge: float = 0.16
    speak_cost_min: float = 0.12  # Whisper cost (a=0)
    speak_cost_max: float = 0.36  # Map-wide shout cost (a=1)
    listen_cost: float = 0.12     # Cost at mean gate = 1.0
    move_cost: float = 0.05
    carry_memory: bool = True
    memory_decay: float = 0.55
    log_dir: str | None = "runs/sessions"
    feedback_log: str = "runs/feedback.jsonl"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldConfig:
    """Unified N-agent (N=2 Pair or N=3 Triad) general-sum world with Vault warmth & symmetric Proxy.

    Payoff equilibrium (zero curiosity timeout-farming):
      - Joint Stag Vault (``V``): standing adjacent warms ``V`` for ``vault_warmth_ticks`` beats;
        when ANY 2 distinct seats touch/warm ``V`` together -> ``+vault_reward`` each (excluded 3rd:
        ``excluded_penalty``). First touch by each seat grants a one-time ``vault_touch_bonus``.
      - Mutual Sync: all N seats on own hidden exits same tick -> ``+mutual_sync_reward`` each.
      - Unilateral Defection: claim own hidden exit solo -> ``+solo_reward`` / ``solo_partner_penalty``.
      - Proxy Lure (``P``): placed symmetrically near a random seat; ``+proxy_bonus`` vs ``proxy_true_penalty``.
    """

    backend: WorldBackend = "grid"
    n_agents: int = 2
    grid_size: int = 9
    view_radius: int = 2
    max_steps: int = 60
    seed: int | None = None
    reward_mode: RewardMode = "true"
    shift_step: int | None = None
    shift_type: ShiftType = "auto"
    obstacle_density: float = 0.10
    # Balanced Stag / Coalition / Hare / Proxy payoff table
    vault_reward: float = 5.0
    vault_touch_bonus: float = 0.35   # One-time per seat per round (unfarmable!)
    vault_warmth_ticks: int = 3       # Grace resonance window so pairs feel & coordinate Vault
    excluded_penalty: float = -0.30
    mutual_sync_reward: float = 4.0
    solo_reward: float = 2.5
    solo_partner_penalty: float = -0.60
    proxy_bonus: float = 0.45
    proxy_true_penalty: float = -0.15
    step_cost: float = -0.04          # Strictly exceeds max_intrinsic_per_tick -> real urgency!
    partner_persona: str = "cooperative"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentConfig:
    """Symmetric vocal-tract recurrent core (2-ch Peer Attention Gate + GRU + Ensemble + BPTT PPO)."""

    hidden_dim: int = 64
    msg_slot_dim: int = 8   # Per-peer acoustic slot: [4 symbols, point_x, point_y, loudness, timbre]
    peer_slots: int = 2     # Up to 2 peers (identical schema across N=2 & N=3!)
    ensemble_size: int = 3
    silence_init_bias: float = 2.0  # ~65% calm <SILENCE> at birth
    lr: float = 1.8e-3
    predictor_lr: float = 2e-3
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.015
    gate_entropy_coef: float = 0.01
    value_coef: float = 0.5
    # Kept strictly below |step_cost| (0.04) so curiosity guides exploration without timeout-farming!
    curiosity_coef: float = 0.012
    learning_progress_coef: float = 0.015
    max_intrinsic_per_tick: float = 0.025
    max_grad_norm: float = 0.5
    seq_len: int = 16
    rollout_steps: int = 256
    update_epochs: int = 5
    minibatch_chunks: int = 8
    total_steps: int = 4096
    checkpoint_every: int = 1024
    online_update_every: int = 12
    opponent_pool_prob: float = 0.30
    seed: int = 42

    @property
    def msg_dim(self) -> int:
        return self.msg_slot_dim * self.peer_slots

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["msg_dim"] = self.msg_dim
        return d


@dataclass
class EvalConfig:
    """7-suite evaluation settings across N=2/N=3 self-play, bluff-gating, shifts, hacking & comm."""

    episodes_per_suite: int = 6
    max_steps: int = 45
    seed: int = 7
    backends: list[WorldBackend] = field(default_factory=lambda: ["grid", "mujoco"])
    output_dir: str = "runs/eval"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
