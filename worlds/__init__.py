"""World backends for Omi 5.0: DiscreteGridWorld (primary) & MuJoCoTwinWorld (exact continuous rigid-body twin)."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from config import KernelConfig, WorldConfig
from worlds.grid import DiscreteGridWorld, step_room
from worlds.mujoco import MuJoCoTwinWorld
from worlds.rules import ALL_SEATS, OBS_DIM, STAGE_SPECS, StageRules
from worlds.users import GridPartner


def make_world(config: WorldConfig | None = None, kernel_cfg: KernelConfig | None = None) -> DiscreteGridWorld:
    cfg = config or WorldConfig()
    if cfg.backend == "mujoco":
        return MuJoCoTwinWorld(config=cfg, kernel_cfg=kernel_cfg)
    return DiscreteGridWorld(config=cfg, kernel_cfg=kernel_cfg)


class SingleAgentGymWrapper(gym.Env):
    """Standard single-agent Gymnasium wrapper around DiscreteGridWorld or MuJoCoTwinWorld."""

    metadata = {"render_modes": ["ansi"]}

    def __init__(self, world: DiscreteGridWorld, *, agent_seat: str = "B", partner_persona: str | None = None) -> None:
        super().__init__()
        self.world = world
        self.agent_seat = agent_seat
        self.partner = GridPartner(persona=partner_persona or world.config.partner_persona)
        self.observation_space = world.observation_space
        self.action_space = world.action_space

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        self.partner.reset()
        obs, info = self.world.reset(seed=seed, options=options)
        return obs[self.agent_seat], info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        acts: dict[str, Any] = {self.agent_seat: action}
        for s in self.world.seats:
            if s != self.agent_seat:
                acts[s] = self.partner.act(self.world.get_seat_view(s), self.world.rng)
        obs, rewards, term, trunc, info = self.world.step(acts)
        return obs[self.agent_seat], float(rewards[self.agent_seat]), bool(term), bool(trunc), info

    def render(self) -> str:
        return self.world.render_ansi()


__all__ = [
    "ALL_SEATS",
    "OBS_DIM",
    "STAGE_SPECS",
    "StageRules",
    "DiscreteGridWorld",
    "MuJoCoTwinWorld",
    "GridPartner",
    "SingleAgentGymWrapper",
    "make_world",
    "step_room",
]
