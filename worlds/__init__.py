"""Omi 10.0 worlds: pure-physics transformable stone matter, 1 Energy Well, stigmergic trails & MuJoCo Twin."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from config import KernelConfig, WorldConfig
from worlds.grid import DiscreteGridWorld, ProceduralGridWorld, step_room
from worlds.mujoco import MuJoCoTwinWorld
from worlds.rules import (
    ALL_SEATS,
    GLYPH_SPECS,
    OBS_DIM,
    GlyphNode,
    ProceduralRoomLayout,
    VitalityRules,
    connected_components,
    generate_procedural_room,
    mutate_stones,
)
from worlds.users import GridPartner, MysteryPartner


def make_world(config: WorldConfig | None = None, kernel_cfg: KernelConfig | None = None) -> ProceduralGridWorld:
    cfg = config or WorldConfig()
    if cfg.backend == "mujoco":
        return MuJoCoTwinWorld(config=cfg, kernel_cfg=kernel_cfg)
    return ProceduralGridWorld(config=cfg, kernel_cfg=kernel_cfg)


class SingleAgentGymWrapper(gym.Env):
    """Standard Gymnasium wrapper around any pure-physics Omi world using agent-internal homeostatic drive."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, world: ProceduralGridWorld, *, seat: str = "B", partner: str = "coop", setpoint: float = 0.85) -> None:
        super().__init__()
        self.world = world
        self.seat = seat
        self.setpoint = float(setpoint)
        self.partner = MysteryPartner(persona=partner)
        self.observation_space = world.observation_space
        self.action_space = world.action_space

    def _drive(self, e: float) -> float:
        d = self.setpoint - float(np.clip(e, 0.0, 1.0))
        return float(d * d) if d >= 0.0 else float(0.15 * d * d)

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.world.reset(seed=seed, options=options)
        self.partner.reset()
        return obs[self.seat], info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        prev_e = self.world.energies[self.seat]
        acts: dict[str, Any] = {}
        for s in self.world.seats:
            if s == self.seat:
                acts[s] = action
            else:
                acts[s] = self.partner.act(self.world.get_seat_view(s), self.world.rng)
        obs, _, term, trunc, info = self.world.step(acts)
        new_e = self.world.energies[self.seat]
        r_homeo = 4.0 * (self._drive(prev_e) - self._drive(new_e)) - (1.0 if new_e <= 1e-6 else 0.0)
        return obs[self.seat], float(r_homeo), term, trunc, info

    def render(self) -> str:
        return self.world.render_ansi(eye_seat=self.seat)


__all__ = [
    "ALL_SEATS",
    "DiscreteGridWorld",
    "GLYPH_SPECS",
    "GlyphNode",
    "GridPartner",
    "MuJoCoTwinWorld",
    "MysteryPartner",
    "OBS_DIM",
    "ProceduralGridWorld",
    "ProceduralRoomLayout",
    "SingleAgentGymWrapper",
    "VitalityRules",
    "connected_components",
    "generate_procedural_room",
    "make_world",
    "mutate_stones",
    "step_room",
]
