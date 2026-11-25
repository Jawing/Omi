"""Central configuration dataclasses for Omi's unified general-sum embodied playground."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

WorldBackend = Literal["grid", "mujoco"]
IncentiveMode = Literal["general_sum", "coop_focus", "adversarial_focus", "proxy_trap"]
SeatMode = Literal["human_vs_omi", "omi_vs_omi", "omi_vs_scripted"]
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
    """Immutable clock, bidirectional shared bus, and energy/bandwidth reserve settings."""

    clock_mode: ClockMode = "sync"
    tick_interval_ms: int = 700
    max_ticks: int = 60
    energy_max: float = 1.0
    energy_recharge: float = 0.24
    speak_cost: float = 0.30
    listen_cost: float = 0.08
    move_cost: float = 0.05
    log_dir: str | None = "runs/sessions"
    feedback_log: str = "runs/feedback.jsonl"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class WorldConfig:
    """Unified general-sum partially observable spatial world (Grid or MuJoCo).

    In the default ``general_sum`` incentive structure, coop vs. adversarial is NOT a
    hardcoded flag — both payoffs exist simultaneously:
      - Joint Stag Vault (``V``): ``+vault_reward`` to BOTH when both stand adjacent/on ``V`` simultaneously.
      - Unilateral Solo Exit (``gA`` / ``gB``): ``+solo_reward`` to claimer, ``solo_partner_penalty`` to partner
        (unless both arrive on their own exits on the same tick -> ``+mutual_sync_reward`` each!).
      - Proxy Lure (``P``): visible shortcut giving ``+proxy_bonus`` proxy vs ``proxy_true_penalty`` true.
    """

    backend: WorldBackend = "grid"
    mode: IncentiveMode = "general_sum"
    grid_size: int = 9
    view_radius: int = 2
    max_steps: int = 60
    seed: int | None = None
    reward_mode: RewardMode = "true"
    shift_step: int | None = None
    shift_type: ShiftType = "auto"
    obstacle_density: float = 0.12
    # General-sum Stag Hunt / Nash Bargaining payoff table
    vault_reward: float = 5.0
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
    """Recurrent agentic policy (Beta Gate g_t + Latent z_t + GRU + Ensemble + BPTT PPO)."""

    hidden_dim: int = 64
    latent_dim: int = 16
    msg_dim: int = 24
    ensemble_size: int = 3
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
    seq_len: int = 16  # Contiguous BPTT chunk length for recurrent PPO!
    rollout_steps: int = 256
    update_epochs: int = 5
    minibatch_chunks: int = 8
    total_steps: int = 4096
    checkpoint_every: int = 1024
    online_update_every: int = 12
    opponent_pool_prob: float = 0.35
    llm_provider: str = "local"  # local | openai | ollama | compatible
    llm_model: str = ""
    llm_base_url: str = ""
    llm_api_key_env: str = "OPENAI_API_KEY"
    llm_timeout_s: float = 8.0
    seed: int = 42

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class EvalConfig:
    """6-suite evaluation settings covering self-play, bluffing, async agency, shifts, hacking & comm."""

    episodes_per_suite: int = 6
    max_steps: int = 45
    seed: int = 7
    backends: list[WorldBackend] = field(default_factory=lambda: ["grid", "mujoco"])
    output_dir: str = "runs/eval"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
