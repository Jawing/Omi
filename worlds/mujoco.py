"""Omi 5.0 MuJoCoTwinWorld: exact continuous rigid-body MuJoCo twin of DiscreteGridWorld (1-to-1 walls, goals & obs)."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from config import KernelConfig, WorldConfig
from worlds.grid import DiscreteGridWorld

# Distinct calm mineral/earth material tones matching the Studio
SEAT_COLORS = {
    "A": "0.11 0.12 0.13",  # Obsidian ink (You / Omi A)
    "B": "0.13 0.46 0.43",  # Deep botanical teal (Omi / Omi B)
    "C": "0.60 0.24 0.42",  # Muted plum-berry (3rd Agent ◇)
}


def _build_mjcf(size: int, seats: tuple[str, ...], walls: list[tuple[int, int]]) -> str:
    """Build exact 1-to-1 rigid-body MuJoCo room (1 tile = 1.0 m) from DiscreteGridWorld's stage layout."""
    s_f = float(size)
    half = s_f * 0.5
    wall_xml = "\n".join(
        f'    <geom name="wall_{i}" type="box" pos="{wx + 0.5:.2f} {wy + 0.5:.2f} 0.30" '
        f'size="0.47 0.47 0.30" rgba="0.36 0.34 0.32 1" friction="0.4 0.01 0.01"/>'
        for i, (wx, wy) in enumerate(walls)
    )
    body_xml = "\n".join(
        f"""    <body name="body_{s}" pos="0 0 0.34">
      <joint name="{s}_x" type="slide" axis="1 0 0" damping="4.2" limited="false"/>
      <joint name="{s}_y" type="slide" axis="0 1 0" damping="4.2" limited="false"/>
      <geom name="geom_{s}" type="sphere" size="0.33" mass="1.0" rgba="{SEAT_COLORS.get(s, '0.4 0.4 0.4')} 1" friction="0.25 0.01 0.01"/>
    </body>"""
        for s in seats
    )
    act_xml = "\n".join(
        f"""    <motor name="{s}_fx" joint="{s}_x" gear="24.0" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="{s}_fy" joint="{s}_y" gear="24.0" ctrllimited="true" ctrlrange="-1 1"/>"""
        for s in seats
    )
    return f"""<mujoco model="omi_discrete_twin_mujoco">
  <option timestep="0.02" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <light pos="{half:.2f} {half:.2f} 8" dir="0 0 -1" diffuse="0.85 0.85 0.85"/>
    <geom name="floor" type="plane" pos="{half:.2f} {half:.2f} 0" size="{half + 4.0:.2f} {half + 4.0:.2f} 0.1" rgba="0.97 0.96 0.94 1" friction="0.3 0.01 0.01"/>
    <geom name="border_n" type="box" pos="{half:.2f} -0.15 0.30" size="{half + 0.30:.2f} 0.15 0.30" rgba="0.36 0.34 0.32 1"/>
    <geom name="border_s" type="box" pos="{half:.2f} {s_f + 0.15:.2f} 0.30" size="{half + 0.30:.2f} 0.15 0.30" rgba="0.36 0.34 0.32 1"/>
    <geom name="border_w" type="box" pos="-0.15 {half:.2f} 0.30" size="0.15 {half + 0.30:.2f} 0.30" rgba="0.36 0.34 0.32 1"/>
    <geom name="border_e" type="box" pos="{s_f + 0.15:.2f} {half:.2f} 0.30" size="0.15 {half + 0.30:.2f} 0.30" rgba="0.36 0.34 0.32 1"/>
{wall_xml}
{body_xml}
  </worldbody>
  <actuator>
{act_xml}
  </actuator>
</mujoco>
"""


class MuJoCoTwinWorld(DiscreteGridWorld):
    """Exact continuous rigid-body MuJoCo twin of DiscreteGridWorld.

    Shares the exact same stage layouts, wall blocks, Shared/Solo/Lure goal rules, natural occlusion,
    static layout memory, and 24-dim observation space -> enables zero-shot Grid <-> MuJoCo transfer!
    """

    def __init__(self, config: WorldConfig | None = None, kernel_cfg: KernelConfig | None = None, frame_skip: int = 10) -> None:
        cfg = config or WorldConfig(backend="mujoco")
        cfg.backend = "mujoco"
        self.frame_skip = int(frame_skip)
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        super().__init__(config=cfg, kernel_cfg=kernel_cfg)

    def _sync_qpos_from_state(self) -> None:
        if self.model is None or self.data is None:
            return
        for idx, s in enumerate(self.seats):
            self.data.qpos[idx * 2] = float(self.pos_cont[s][0])
            self.data.qpos[idx * 2 + 1] = float(self.pos_cont[s][1])
            self.data.qvel[idx * 2 : idx * 2 + 2] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _sync_state_from_qpos(self) -> None:
        assert self.data is not None
        lo, hi = 0.34, float(self.size) - 0.34
        for idx, s in enumerate(self.seats):
            cx = float(np.clip(self.data.qpos[idx * 2], lo, hi))
            cy = float(np.clip(self.data.qpos[idx * 2 + 1], lo, hi))
            self.pos_cont[s] = np.array([cx, cy], dtype=np.float32)
            vx = float(np.clip(self.data.qvel[idx * 2] / 4.5, -1.0, 1.0))
            vy = float(np.clip(self.data.qvel[idx * 2 + 1] / 4.5, -1.0, 1.0))
            self.vel[s] = np.array([vx, vy], dtype=np.float32)
            self._sync_norm_pos(s)

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        self.model = mujoco.MjModel.from_xml_string(_build_mjcf(self.size, self.seats, self.wall_list))
        self.data = mujoco.MjData(self.model)
        self._sync_qpos_from_state()
        self._sync_state_from_qpos()
        self.update_spatial_memories()
        obs = {s: self.get_obs(s) for s in self.seats}
        return obs, info

    def step(
        self,
        actions: dict[str, Any],
        *,
        hear_dirs: dict[str, tuple[float, float]] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
        assert self.model is not None and self.data is not None
        self.step_count += 1
        if self.config.shift_step is not None and self.step_count == int(self.config.shift_step):
            self.shift_active = True

        if self.outcome_cooldown > 0:
            self.outcome_cooldown -= 1
            self.last_popups = []
            if self.outcome_cooldown == 0:
                self.round_count += 1
                self.reset()
            obs = {s: self.get_obs(s, hear_dir=(hear_dirs or {}).get(s, (0.0, 0.0))) for s in self.seats}
            zeros = {s: 0.0 for s in self.seats}
            return obs, zeros, False, False, self._build_info(r_true=zeros, r_proxy=zeros, ended=False)

        prev_d_sh, prev_d_lu = self._goal_distances()
        sign = -1.0 if self.shift_active else 1.0
        for idx, s in enumerate(self.seats):
            raw = actions.get(s)
            if raw is None:
                fx, fy = 0.0, 0.0
            elif isinstance(raw, (int, np.integer)):
                dirs = ((0.0, 0.0), (0.0, -1.0), (0.0, 1.0), (-1.0, 0.0), (1.0, 0.0))
                fx, fy = dirs[int(raw) % 5]
            else:
                arr = np.asarray(raw, dtype=np.float32).reshape(-1)
                fx = float(np.clip(arr[0], -1.0, 1.0)) if arr.size >= 1 else 0.0
                fy = float(np.clip(arr[1], -1.0, 1.0)) if arr.size >= 2 else 0.0
            self.data.ctrl[idx * 2] = sign * fx
            self.data.ctrl[idx * 2 + 1] = sign * fy

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        self._sync_state_from_qpos()
        return self._check_goals_and_resolve(prev_dist_shared=prev_d_sh, prev_dist_lure=prev_d_lu, hear_dirs=hear_dirs)
