"""MuJoCo rigid-body backend sharing Omi's exact 2D wave PDE, stone cylinders/shadows, conserved warmth & trials."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from config import KernelConfig, WorldConfig
from worlds.field import LivingFieldWorld

ARENA_HALF = 2.4
# Calm, meaningfully distinct mineral/earth material tones matching the neutral Studio
SEAT_COLORS = {
    "A": "0.11 0.12 0.13",  # Obsidian ink (You / Omi A)
    "B": "0.14 0.45 0.42",  # Deep botanical teal (Omi / Omi B)
    "C": "0.64 0.23 0.28",  # Muted crimson-plum (Rival / Other)
    "D": "0.17 0.41 0.58",  # Mineral steel-blue (4th peer)
}


def _build_mjcf(seats: tuple[str, ...], stones: list[dict[str, float]]) -> str:
    h = ARENA_HALF
    stone_xml = "\n".join(
        f'    <geom name="stone_{i}" type="cylinder" pos="{float(st["x"]) * h:.3f} {float(st["y"]) * h:.3f} 0.25" '
        f'size="{float(st["r"]) * h:.3f} 0.25" rgba="0.35 0.34 0.32 1" friction="0.6 0.01 0.01"/>'
        for i, st in enumerate(stones)
    )
    body_xml = "\n".join(
        f"""    <body name="body_{s}" pos="0 0 0.20">
      <joint name="{s}_x" type="slide" axis="1 0 0" damping="2.1" limited="false"/>
      <joint name="{s}_y" type="slide" axis="0 1 0" damping="2.1" limited="false"/>
      <geom name="geom_{s}" type="sphere" size="0.165" mass="1.0" rgba="{SEAT_COLORS[s]} 1" friction="0.4 0.01 0.01"/>
    </body>"""
        for s in seats
    )
    act_xml = "\n".join(
        f"""    <motor name="{s}_fx" joint="{s}_x" gear="14.0" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="{s}_fy" joint="{s}_y" gear="14.0" ctrllimited="true" ctrlrange="-1 1"/>"""
        for s in seats
    )
    return f"""<mujoco model="omi_minimal_mujoco">
  <option timestep="0.02" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <light pos="0 0 6" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="{h + 12.0:.2f} {h + 12.0:.2f} 0.1" rgba="0.96 0.96 0.94 1" friction="0.5 0.01 0.01"/>
    <geom name="wall_n" type="box" pos="0 {h + 0.12:.2f} 0.25" size="{h + 0.24:.2f} 0.12 0.25" rgba="0.35 0.34 0.32 1"/>
    <geom name="wall_s" type="box" pos="0 {-h - 0.12:.2f} 0.25" size="{h + 0.24:.2f} 0.12 0.25" rgba="0.35 0.34 0.32 1"/>
    <geom name="wall_e" type="box" pos="{h + 0.12:.2f} 0 0.25" size="0.12 {h + 0.24:.2f} 0.25" rgba="0.35 0.34 0.32 1"/>
    <geom name="wall_w" type="box" pos="{-h - 0.12:.2f} 0 0.25" size="0.12 {h + 0.24:.2f} 0.25" rgba="0.35 0.34 0.32 1"/>
{stone_xml}
{body_xml}
  </worldbody>
  <actuator>
{act_xml}
  </actuator>
</mujoco>
"""


class MuJoCoFieldWorld(LivingFieldWorld):
    """Rigid-body MuJoCo room inheriting Omi's exact 2D wave PDE, stone cylinders, sight shadows & conserved warmth."""

    def __init__(self, config: WorldConfig | None = None, kernel_cfg: KernelConfig | None = None, frame_skip: int = 8) -> None:
        cfg = config or WorldConfig(backend="mujoco")
        cfg.backend = "mujoco"
        self.frame_skip = int(frame_skip)
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.friction_dropped: bool = False
        super().__init__(config=cfg, kernel_cfg=kernel_cfg)

    def _sync_qpos_from_state(self) -> None:
        if self.model is None or self.data is None:
            return
        for idx, s in enumerate(self.seats):
            if self.alive.get(s, False):
                self.data.qpos[idx * 2] = float(self.pos[s][0]) * ARENA_HALF
                self.data.qpos[idx * 2 + 1] = float(self.pos[s][1]) * ARENA_HALF
            else:
                self.data.qpos[idx * 2] = 6.0 + 1.5 * idx
                self.data.qpos[idx * 2 + 1] = 6.0
                self.data.qvel[idx * 2 : idx * 2 + 2] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _sync_state_from_qpos(self) -> None:
        assert self.data is not None
        for idx, s in enumerate(self.seats):
            if self.alive.get(s, False):
                self.pos[s] = np.clip(self.data.qpos[idx * 2 : idx * 2 + 2] / ARENA_HALF, -0.95, 0.95).astype(np.float32)
                self.vel[s] = np.clip(self.data.qvel[idx * 2 : idx * 2 + 2] / 12.0, -1.0, 1.0).astype(np.float32)
            else:
                self.vel[s] = np.zeros(2, dtype=np.float32)

    def embody_seat(self, seat: str) -> bool:
        ok = super().embody_seat(seat)
        if ok:
            self._sync_qpos_from_state()
        return ok

    def toggle_other(self, seat: str = "C") -> bool:
        res = super().toggle_other(seat)
        self._sync_qpos_from_state()
        return res

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        self.friction_dropped = False
        obs, info = super().reset(seed=seed, options=options)
        self.model = mujoco.MjModel.from_xml_string(_build_mjcf(self.seats, self.stones))
        self.data = mujoco.MjData(self.model)
        self.data.qvel[:] = 0.0
        self._sync_qpos_from_state()
        self._sync_state_from_qpos()
        obs = {s: self.get_obs(s) for s in self.seats}
        return obs, info

    def trigger_shift(self, shift_type: str | None = None) -> str:
        chosen = shift_type or self.config.shift_type
        if chosen == "auto":
            chosen = str(self.rng.choice(["friction_drop", "wind", "invert_controls"]))
        if chosen == "friction_drop" and self.model is not None:
            self.model.geom_friction[:, 0] = np.clip(self.model.geom_friction[:, 0] * 0.25, 0.03, 1.0)
            self.friction_dropped = True
            self.shift_applied = chosen
            return chosen
        return super().trigger_shift(chosen)

    def step(
        self,
        actions: dict[str, np.ndarray | list[float] | None],
        *,
        emitted_waves: list[dict[str, Any]] | None = None,
        gate_means: dict[str, float] | None = None,
        peer_openness: dict[str, float] | None = None,
        wave_transfers: dict[str, float] | None = None,
        wave_dissipated: float = 0.0,
        wave_energy: float = 0.0,
        hear_dirs: dict[str, tuple[float, float]] | None = None,
        field_dirs: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
        assert self.model is not None and self.data is not None
        self.step_count += 1
        if self.config.shift_step is not None and self.step_count == int(self.config.shift_step):
            self.trigger_shift(self.config.shift_type)

        prev_e = {s: float(self.energies[s]) for s in self.seats}
        for s in self.seats:
            self.contacts[s] = False

        sign = -1.0 if self.invert_controls else 1.0
        for idx, s in enumerate(self.seats):
            if not self.alive.get(s, False):
                self.last_forces[s] = np.zeros(2, dtype=np.float32)
                self.data.ctrl[idx * 2 : idx * 2 + 2] = 0.0
                continue
            raw = actions.get(s)
            f = np.zeros(2, dtype=np.float32) if raw is None else np.clip(np.asarray(raw, dtype=np.float32).reshape(2), -1.0, 1.0)
            self.last_forces[s] = f
            self.data.ctrl[idx * 2] = float(sign * f[0])
            self.data.ctrl[idx * 2 + 1] = float(sign * f[1])

        geom_to_seat = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{s}"): s for s in self.seats}
        wind_force = self.wind * 75.0
        wave_forces = {
            s: (
                tuple(-g * 6.0 for g in self.sample_grad(self.u_field, float(self.pos[s][0]), float(self.pos[s][1]), h=0.06))
                if self.alive.get(s, False)
                else (0.0, 0.0)
            )
            for s in self.seats
        }

        for _ in range(self.frame_skip):
            for idx, s in enumerate(self.seats):
                if self.alive.get(s, False):
                    wfx, wfy = wave_forces[s]
                    self.data.qfrc_applied[idx * 2] = float(wind_force[0]) + wfx
                    self.data.qfrc_applied[idx * 2 + 1] = float(wind_force[1]) + wfy
                else:
                    self.data.qfrc_applied[idx * 2 : idx * 2 + 2] = 0.0
            mujoco.mj_step(self.model, self.data)
            for ci in range(int(self.data.ncon)):
                c = self.data.contact[ci]
                s1, s2 = geom_to_seat.get(int(c.geom1)), geom_to_seat.get(int(c.geom2))
                if s1 and s2 and s1 != s2 and self.alive.get(s1, False) and self.alive.get(s2, False):
                    self.contacts[s1] = True
                    self.contacts[s2] = True

        self._sync_state_from_qpos()
        if any(self.contacts.values()):
            self.episode_contacts += 1

        absorbed, field_echoes, dissolved = self._step_waves_and_metabolism(
            emitted_waves=emitted_waves or [],
            gate_means=gate_means or {},
            wave_transfers=wave_transfers or {},
            wave_dissipated=wave_dissipated,
        )
        if dissolved:
            self._sync_qpos_from_state()

        r_true, r_proxy = self._compute_rewards(prev_e, absorbed, dissolved)
        rewards = self._select_rewards(r_true, r_proxy)
        obs = {
            s: self.get_obs(
                s,
                hear_dir=(hear_dirs or {}).get(s, (0.0, 0.0)),
                field_dir=(field_dirs or {}).get(s, (0.0, 0.0)),
            )
            for s in self.seats
        }
        term = (not self.config.continuous_flow) and (len(self.alive_seats) == 0)
        trunc = (not self.config.continuous_flow) and (self.step_count >= self.max_steps)
        info = self._build_info(
            wave_energy=wave_energy,
            field_echoes=field_echoes,
            dissolved=dissolved,
            r_true=r_true,
            r_proxy=r_proxy,
            absorbed=absorbed,
        )
        return obs, rewards, term, trunc, info
