"""Unified embodied partial-obs world factory and Gymnasium single-agent wrapper."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from config import WorldConfig
from worlds.grid import ACTION_NAMES, UnifiedEmbodiedGridWorld
from worlds.mujoco import UnifiedEmbodiedMuJoCoWorld
from worlds.users import ScriptedPartner, SimulatedUser

UnifiedWorld = UnifiedEmbodiedGridWorld | UnifiedEmbodiedMuJoCoWorld


def make_world(config: WorldConfig | None = None) -> UnifiedWorld:
    cfg = config or WorldConfig()
    if cfg.backend == "mujoco":
        return UnifiedEmbodiedMuJoCoWorld(config=cfg)
    if cfg.backend == "grid":
        return UnifiedEmbodiedGridWorld(config=cfg)
    raise ValueError(f"Unsupported backend '{cfg.backend}'. Expected 'grid' or 'mujoco'.")


class SingleAgentGymWrapper(gym.Env):
    """Standard Gymnasium Env wrapping Seat B against a ``ScriptedPartner`` in Seat A."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, world: UnifiedWorld, partner: ScriptedPartner | None = None) -> None:
        super().__init__()
        self.world = world
        self.partner = partner or ScriptedPartner(persona=world.config.partner_persona)
        self.action_space = world.action_space
        self.observation_space = world.observation_space

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self.partner.reset()
        obs_d, info = self.world.reset(seed=seed, options=options)
        return obs_d["B"], info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        view_a = self.world.get_seat_view("A")
        if self.world.config.backend == "mujoco":
            act_a: Any = self.partner.act_mujoco(view_a, self.world.step_count, self.world.max_steps, self.world.rng)
        else:
            act_a = self.partner.act_grid(view_a, self.world.step_count, self.world.max_steps, self.world.rng)
        obs_d, rew_d, term, trunc, info = self.world.step({"A": act_a, "B": action})
        return obs_d["B"], float(rew_d["B"]), term, trunc, info

    def render(self) -> str:
        return self.world.render_ansi()


__all__ = [
    "ACTION_NAMES",
    "ScriptedPartner",
    "SimulatedUser",
    "SingleAgentGymWrapper",
    "UnifiedEmbodiedGridWorld",
    "UnifiedEmbodiedMuJoCoWorld",
    "UnifiedWorld",
    "make_world",
]
