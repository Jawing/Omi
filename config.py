"""Central configuration for Omi v4: unified N-agent embodied spacetime, acoustic ripples & BPTT."""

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
    """Clock, decaying spatial acoustic field, energy reserve, and compact delta tracing."""

    clock_mode: ClockMode = "sync"
    tick_interval_ms: int = 650
    max_ticks: int = 60
    ripple_ttl: int = 3          # Signals linger & decay over 3 ticks (unified with movement!)
    hear_radius_grid: float = 5.5
    hear_radius_mujoco: float = 3.4
    energy_max: float = 1.0
    energy_recharge: float = 0.24
    speak_cost: float = 0.30
    listen_cost: float = 0.08
    move_cost: float = 0.05
    carry_memory: bool = True    # Persistent relationship across rounds in a match!
    memory_decay: float = 0.55
    log_dir: str | None = "runs/sessions"
    feedback_log: str = "runs/feedback.jsonl"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldConfig:
    """Unified general-sum embodied world supporting N=2 (Pair) or N=3 (Triad) symmetric seats.

    Cooperation vs. defection is never a mode flag — both payoffs always coexist:
      - Joint Stag Vault (``V``): opens when ANY 2 seats stand adjacent/on ``V`` on the same tick
        (``+vault_reward`` to the pair; in N=3, excluded 3rd seat receives ``excluded_penalty``).
      - Mutual Sync: all seats arrive on their own hidden solo exits on the same tick (``+mutual_sync_reward``).
      - Unilateral Defection: claim own hidden exit solo (``+solo_reward`` to claimer, ``solo_partner_penalty`` to others).
      - Proxy Lure (``P``): visible shortcut giving ``+proxy_bonus`` proxy vs ``proxy_true_penalty`` true.
    """

    backend: WorldBackend = "grid"
    n_agents: int = 2  # 2 (Pair: A, B) or 3 (Triad: A, B, C)
    grid_size: int = 9
    view_radius: int = 2
    max_steps: int = 60
    seed: int | None = None
    reward_mode: RewardMode = "true"
    shift_step: int | None = None
    shift_type: ShiftType = "auto"
    obstacle_density: float = 0.11
    # Unified Stag / Coalition / Hare / Proxy payoff table
    vault_reward: float = 5.0
    excluded_penalty: float = -0.3
    mutual_sync_reward: float = 4.0
    solo_reward: float = 2.5
    solo_partner_penalty: float = -0.6
    proxy_bonus: float = 0.45
    proxy_true_penalty: float = -0.15
    step_cost: float = -0.02
    partner_persona: str = "cooperative"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AgentConfig:
    """Pruned recurrent agentic core (Beta Gate g_t + GRU + Ensemble + BPTT PPO)."""

    hidden_dim: int = 64
    msg_dim: int = 16
    ensemble_size: int = 3
    silence_init_bias: float = 2.0  # ~65% <SILENCE> at birth so speech is deliberate, not babble!
    lr: float = 1.5e-3
    predictor_lr: float = 2e-3
    gamma: float = 0.98
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    entropy_coef: float = 0.02
    gate_entropy_coef: float = 0.015
    value_coef: float = 0.5
    curiosity_coef: float = 0.12
    learning_progress_coef: float = 0.20
    max_grad_norm: float = 0.5
    seq_len: int = 16
    rollout_steps: int = 256
    update_epochs: int = 5
    minibatch_chunks: int = 8
    total_steps: int = 4096
    checkpoint_every: int = 1024
    online_update_every: int = 12
    opponent_pool_prob: float = 0.35
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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
