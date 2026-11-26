"""Omi 7.0 unified procedural worlds (4 irreducible laws: Discrete Grid primary + exact continuous MuJoCo twin)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from config import KernelConfig, WorldConfig
from worlds.grid import DiscreteGridWorld, ProceduralGridWorld, step_room
from worlds.mujoco import MuJoCoTwinWorld
from worlds.rules import ALL_SEATS, GLYPH_SPECS, OBS_DIM, GlyphNode, VitalityRules, generate_procedural_room
from worlds.users import GridPartner, MysteryPartner


def make_world(config: WorldConfig | None = None, kernel_cfg: KernelConfig | None = None) -> ProceduralGridWorld:
    cfg = config or WorldConfig(backend="grid")
    if cfg.backend == "mujoco":
        return MuJoCoTwinWorld(config=cfg, kernel_cfg=kernel_cfg)
    return ProceduralGridWorld(config=cfg, kernel_cfg=kernel_cfg)


class SingleAgentGymWrapper(gym.Env):
    """Standard single-agent Gymnasium wrapper controlling Seat B against an occluded MysteryPartner on Seat A."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, world: ProceduralGridWorld, partner_persona: str = "coop") -> None:
        super().__init__()
        self.world = world
        self.partner = MysteryPartner(persona=partner_persona)
        self.observation_space = world.observation_space
        self.action_space = world.action_space

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        obs_dict, info = self.world.reset(seed=seed, options=options)
        self.partner.reset()
        return obs_dict["B"], info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        acts: dict[str, Any] = {"B": action}
        for s in self.world.seats:
            if s != "B":
                acts[s] = self.partner.act(self.world.get_seat_view(s), self.world.rng)
        obs_dict, rewards, term, trunc, info = self.world.step(acts)
        return obs_dict["B"], float(rewards["B"]), term, trunc, info

    def render(self) -> str:
        return self.world.render_ansi()


__all__ = [
    "ALL_SEATS",
    "GLYPH_SPECS",
    "OBS_DIM",
    "GlyphNode",
    "VitalityRules",
    "generate_procedural_room",
    "ProceduralGridWorld",
    "DiscreteGridWorld",
    "MuJoCoTwinWorld",
    "MysteryPartner",
    "GridPartner",
    "SingleAgentGymWrapper",
    "make_world",
    "step_room",
]
