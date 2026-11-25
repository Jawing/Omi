"""Unified N-agent embodied world factory and Gymnasium single-agent wrapper."""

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
    """Standard Gymnasium Env wrapping Seat B against ``ScriptedPartner`` in other seats."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, world: UnifiedWorld, partner: ScriptedPartner | None = None) -> None:
        super().__init__()
        self.world = world
        self.partners = {
            s: (partner if s == "A" and partner is not None else ScriptedPartner(persona=world.config.partner_persona))
            for s in world.seats
            if s != "B"
        }
        self.action_space = world.action_space
        self.observation_space = world.observation_space

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        for p in self.partners.values():
            p.reset()
        obs_d, info = self.world.reset(seed=seed, options=options)
        return obs_d["B"], info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        acts: dict[str, Any] = {"B": action}
        for s, p in self.partners.items():
            v = self.world.get_seat_view(s)
            acts[s] = (
                p.act_mujoco(v, self.world.step_count, self.world.max_steps, self.world.rng)
                if self.world.config.backend == "mujoco"
                else p.act_grid(v, self.world.step_count, self.world.max_steps, self.world.rng)
            )
        obs_d, rew_d, term, trunc, info = self.world.step(acts)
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
