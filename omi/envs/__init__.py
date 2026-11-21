"""Environment factory for Omi multi-agent Gymnasium and MuJoCo arenas."""

from __future__ import annotations

from omi.config import EnvConfig
from omi.envs.grid_arena import OmiGridEnv
from omi.envs.mujoco_arena import OmiMuJoCoEnv
from omi.envs.simulated_users import SimulatedUser


def make_env(
    config: EnvConfig | None = None,
    user_policy: SimulatedUser | None = None,
    render_mode: str = "ansi",
) -> OmiGridEnv | OmiMuJoCoEnv:
    """Instantiate either the Gymnasium grid arena or MuJoCo physics arena."""
    cfg = config or EnvConfig()
    if cfg.backend == "mujoco":
        return OmiMuJoCoEnv(config=cfg, user_policy=user_policy, render_mode=render_mode)
    return OmiGridEnv(config=cfg, user_policy=user_policy, render_mode=render_mode)


__all__ = ["OmiGridEnv", "OmiMuJoCoEnv", "SimulatedUser", "make_env"]
