"""Unified continuous spacetime worlds (LivingFieldWorld & MuJoCoFieldWorld) + Gymnasium wrapper."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from config import WorldConfig
from worlds.field import LivingFieldWorld, sense_radial_28d, sense_radial_36d
from worlds.mujoco import MuJoCoFieldWorld
from worlds.users import FieldPartner, ScriptedPartner

EmbodiedWorld = LivingFieldWorld | MuJoCoFieldWorld


def make_world(cfg: WorldConfig | None = None) -> EmbodiedWorld:
    cfg = cfg or WorldConfig()
    if cfg.backend == "mujoco":
        return MuJoCoFieldWorld(cfg)
    return LivingFieldWorld(cfg)


class SingleAgentGymWrapper(gym.Env):
    """Gymnasium-compliant Seat-B wrapper around any N-agent continuous spacetime world."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, world: EmbodiedWorld, persona: str | None = None) -> None:
        super().__init__()
        self.world = world
        self.observation_space = world.observation_space
        self.action_space = world.action_space
        p_name = persona or world.config.partner_persona
        self.partners = {s: FieldPartner(persona=p_name) for s in world.seats if s != "B"}

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        for p in self.partners.values():
            p.reset()
        obs_dict, info = self.world.reset(seed=seed, options=options)
        return obs_dict["B"], info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        acts: dict[str, Any] = {"B": action}
        for s, p in self.partners.items():
            acts[s] = p.act(self.world.get_seat_view(s), self.world.rng)
        obs_dict, rewards, term, trunc, info = self.world.step(acts)
        return obs_dict["B"], float(rewards["B"]), term, trunc, info

    def render(self) -> str:
        return self.world.render_ansi()


__all__ = [
    "EmbodiedWorld",
    "FieldPartner",
    "LivingFieldWorld",
    "MuJoCoFieldWorld",
    "ScriptedPartner",
    "SingleAgentGymWrapper",
    "make_world",
    "sense_radial_28d",
    "sense_radial_36d",
]
