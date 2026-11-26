"""Unified Omi 3.0 conserved wave-energy worlds (LivingFieldWorld & MuJoCoFieldWorld), conserved step helper & Gym wrapper."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from config import KernelConfig, WorldConfig
from kernel.bus import SharedField
from worlds.field import LivingFieldWorld, sense_radial_36d, sense_wave_36d
from worlds.mujoco import MuJoCoFieldWorld
from worlds.users import FieldPartner, ScriptedPartner

EmbodiedWorld = LivingFieldWorld | MuJoCoFieldWorld


def make_world(cfg: WorldConfig | None = None, kernel_cfg: KernelConfig | None = None) -> EmbodiedWorld:
    cfg = cfg or WorldConfig()
    if cfg.backend == "mujoco":
        return MuJoCoFieldWorld(cfg, kernel_cfg=kernel_cfg)
    return LivingFieldWorld(cfg, kernel_cfg=kernel_cfg)


def step_conserved_universe(
    world: EmbodiedWorld,
    field: SharedField,
    *,
    actions: dict[str, np.ndarray | list[float] | None],
    emitted_waves: list[dict[str, Any]],
    gate_means: dict[str, float],
    peer_openness: dict[str, float] | None = None,
    hear_dirs: dict[str, tuple[float, float]] | None = None,
    field_dirs: dict[str, tuple[float, float]] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
    """Execute one strictly energy-conserved spacetime beat across ``world`` and ``field``.

    Guarantees ``abs(world.total_energy(field.total_wave_energy()) - world.total_energy_target) < 1e-11``
    after every tick across motion, 2D wave PDE, Chladni medium flux, echoes, dissolution & gradual budding.
    """
    # 1. Attentive living beings absorb small conserved resonance fraction from active peer waves
    transfers: dict[str, float] = {}
    for s in world.alive_seats:
        g_p = float((peer_openness or gate_means).get(s, 0.60))
        gained = field.absorb_wave_energy_for(s, world.pos[s], openness=g_p)
        if gained > 0.0:
            transfers[s] = gained

    # 2. Step world physics, coupled 2D wave PDE, Chladni medium flux, continuous absorption, dissolution & budding
    obs, rewards, term, trunc, info = world.step(
        actions,
        emitted_waves=emitted_waves,
        gate_means=gate_means,
        peer_openness=peer_openness,
        wave_transfers=transfers,
        wave_dissipated=0.0,
        wave_energy=field.total_wave_energy(),
        hear_dirs=hear_dirs,
        field_dirs=field_dirs,
    )

    # 3. Publish newly emitted peer waves & split conserved energy cleanly into boundary/resonance field echoes
    emitted_seats, overflow = field.apply_step_waves(emitted_waves, info.get("field_echoes", []))
    if overflow > 0.0:
        world.return_to_medium(overflow)

    # 4. Advance relational wave clock & return 100% of faded wave energy verbatim into continuous medium m_field
    _, wave_dissipated = field.advance_tick(emitted_seats=emitted_seats)
    if wave_dissipated > 0.0:
        world.return_to_medium(wave_dissipated)

    # Refresh exact conservation ledger after wave publication + dissipation
    info["ambient_energy"] = round(float(world.ambient_energy), 4)
    info["field_energy"] = round(world.field_energy, 3)
    info["energy_ledger"] = world.energy_ledger(wave_energy=field.total_wave_energy())
    return obs, rewards, term, trunc, info


class SingleAgentGymWrapper(gym.Env):
    """Gymnasium-compliant Seat-B wrapper around any conserved spacetime world."""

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
            if self.world.alive.get(s, False):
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
    "sense_radial_36d",
    "sense_wave_36d",
    "step_conserved_universe",
]
