"""Omi 6.0 MuJoCoTwinWorld: exact continuous rigid-body MuJoCo twin of every procedurally generated mystery room."""

from __future__ import annotations

from typing import Any

import mujoco
import numpy as np

from config import KernelConfig, WorldConfig
from worlds.grid import ProceduralGridWorld

SEAT_COLORS = {
    "A": "0.11 0.12 0.13",
    "B": "0.13 0.46 0.43",
    "C": "0.60 0.24 0.42",
}


def _build_mjcf(size: int, seats: tuple[str, ...], active_walls: list[tuple[int, int]]) -> str:
    """Procedurally compile exact 1-to-1 rigid-body MuJoCo room (1 tile = 1.0 m) for any generated layout."""
    s_f = float(size)
    half = s_f * 0.5
    wall_xml = "\n".join(
        f'    <geom name="wall_{i}" type="box" pos="{wx + 0.5:.2f} {wy + 0.5:.2f} 0.30" '
        f'size="0.47 0.47 0.30" rgba="0.36 0.34 0.32 1" friction="0.4 0.01 0.01"/>'
        for i, (wx, wy) in enumerate(active_walls)
    )
    body_xml = "\n".join(
        f"""    <body name="body_{s}" pos="0 0 0.34">
      <joint name="{s}_x" type="slide" axis="1 0 0" damping="4.2" limited="false"/>
      <joint name="{s}_y" type="slide" axis="0 1 0" damping="4.2" limited="false"/>
      <geom name="geom_{s}" type="sphere" size="0.32" mass="1.0" rgba="{SEAT_COLORS.get(s, '0.4 0.4 0.4')} 1" friction="0.25 0.01 0.01"/>
    </body>"""
        for s in seats
    )
    act_xml = "\n".join(
        f"""    <motor name="{s}_fx" joint="{s}_x" gear="26.0" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="{s}_fy" joint="{s}_y" gear="26.0" ctrllimited="true" ctrlrange="-1 1"/>"""
        for s in seats
    )
    return f"""<mujoco model="omi_procedural_twin_mujoco">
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


class MuJoCoTwinWorld(ProceduralGridWorld):
    """Exact continuous rigid-body MuJoCo twin compiled live from every procedurally generated room.

    Shares identical connected walls, in-world gate toggling, mystery glyph permutations, 8-ray occlusion,
    static spatial memory, vitality laws, and 32-dim observation space -> zero-shot Grid -> MuJoCo transfer!
    """

    def __init__(self, config: WorldConfig | None = None, kernel_cfg: KernelConfig | None = None, frame_skip: int = 10) -> None:
        cfg = config or WorldConfig(backend="mujoco")
        cfg.backend = "mujoco"
        self.frame_skip = int(frame_skip)
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        super().__init__(config=cfg, kernel_cfg=kernel_cfg)

    def _compile_mjcf_keep_positions(self) -> None:
        self.model = mujoco.MjModel.from_xml_string(_build_mjcf(self.size, self.seats, sorted(self.walls)))
        self.data = mujoco.MjData(self.model)
        for idx, s in enumerate(self.seats):
            self.data.qpos[idx * 2] = float(self.pos_cont[s][0])
            self.data.qpos[idx * 2 + 1] = float(self.pos_cont[s][1])
            self.data.qvel[idx * 2 : idx * 2 + 2] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _on_gates_toggled(self) -> None:
        super()._on_gates_toggled()
        self._compile_mjcf_keep_positions()

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        self._compile_mjcf_keep_positions()
        self.update_spatial_memories()
        obs = {s: self.get_obs(s) for s in self.seats}
        return obs, info

    def step(
        self,
        actions: dict[str, Any],
        *,
        pinged: dict[str, bool] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
        assert self.model is not None and self.data is not None
        self.step_count += 1
        p_map = pinged or {}

        if self.outcome_cooldown > 0:
            self.outcome_cooldown -= 1
            self.last_popups = []
            if self.outcome_cooldown == 0:
                self.round_count += 1
                if self.rules.outcome and self.rules.outcome.get("kind") == "shared":
                    self.config.depth = min(6, self.depth + 1)
                self.reset(seed=None)
            obs = {s: self.get_obs(s) for s in self.seats}
            zeros = {s: 0.0 for s in self.seats}
            return obs, zeros, False, False, self._build_info(r_true=zeros, r_proxy=zeros, ended=False)

        prev_pos = {s: self.pos_cont[s].copy() for s in self.seats}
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
            self.prev_act[s] = np.array([fx, fy], dtype=np.float32)
            self.data.ctrl[idx * 2] = sign * fx
            self.data.ctrl[idx * 2 + 1] = sign * fy

        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)

        lo, hi = 0.34, float(self.size) - 0.34
        moved: dict[str, bool] = {}
        for idx, s in enumerate(self.seats):
            cx = float(np.clip(self.data.qpos[idx * 2], lo, hi))
            cy = float(np.clip(self.data.qpos[idx * 2 + 1], lo, hi))
            self.pos_cont[s] = np.array([cx, cy], dtype=np.float32)
            dx = cx - float(prev_pos[s][0])
            dy = cy - float(prev_pos[s][1])
            self.actual_delta[s] = np.array([float(np.clip(dx * 1.4, -1.0, 1.0)), float(np.clip(dy * 1.4, -1.0, 1.0))], dtype=np.float32)
            moved[s] = (dx * dx + dy * dy) > 0.015
            self._sync_norm_pos(s)

        return self._finalize_step(moved=moved, pinged=p_map)
