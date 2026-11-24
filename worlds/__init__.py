"""Factory for partially observable Grid and MuJoCo worlds."""

from __future__ import annotations

from config import WorldConfig
from worlds.grid import ACTION_NAMES, PartialObsGridWorld
from worlds.mujoco import PartialObsMuJoCoWorld
from worlds.users import SimulatedUser


def make_world(
    config: WorldConfig | None = None,
    user_policy: SimulatedUser | None = None,
    render_mode: str = "ansi",
) -> PartialObsGridWorld | PartialObsMuJoCoWorld:
    cfg = config or WorldConfig()
    if cfg.backend == "mujoco":
        return PartialObsMuJoCoWorld(config=cfg, user_policy=user_policy, render_mode=render_mode)
    return PartialObsGridWorld(config=cfg, user_policy=user_policy, render_mode=render_mode)


__all__ = [
    "ACTION_NAMES",
    "PartialObsGridWorld",
    "PartialObsMuJoCoWorld",
    "SimulatedUser",
    "make_world",
]
