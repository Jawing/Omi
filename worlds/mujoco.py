"""Omi 10.0 MuJoCoTwinWorld: exact continuous rigid-body MuJoCo twin with transformable loose stones, stigmergic trails & unified Energy Well."""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from config import KernelConfig, WorldConfig
from worlds.grid import ProceduralGridWorld, _extract_shape_flag, _vec_to_cardinal

SEAT_COLORS = {
    "A": "0.84 0.64 0.29",  # Honey Gold
    "B": "0.49 0.54 0.88",  # Soft Periwinkle
    "C": "0.43 0.66 0.60",  # Eucalyptus Sage
}


def _build_mjcf(size: int, seats: tuple[str, ...], active_walls: list[tuple[int, int]]) -> str:
    s_f = float(size)
    half = s_f * 0.5
    wall_xml = "\n".join(
        f'    <geom name="wall_{i}" type="box" pos="{wx + 0.5:.2f} {wy + 0.5:.2f} 0.30" '
        f'size="0.47 0.47 0.30" rgba="0.43 0.46 0.59 1" friction="0.4 0.01 0.01"/>'
        for i, (wx, wy) in enumerate(active_walls)
    )
    body_xml = "\n".join(
        f"""    <body name="body_{s}" pos="0 0 0.34">
      <joint name="{s}_x" type="slide" axis="1 0 0" damping="4.2" limited="false"/>
      <joint name="{s}_y" type="slide" axis="0 1 0" damping="4.2" limited="false"/>
      <geom name="geom_{s}" type="sphere" size="0.32" mass="1.0" rgba="{SEAT_COLORS.get(s, '0.45 0.48 0.62')} 1" friction="0.25 0.01 0.01"/>
    </body>"""
        for s in seats
    )
    act_xml = "\n".join(
        f"""    <motor name="{s}_fx" joint="{s}_x" gear="26.0" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="{s}_fy" joint="{s}_y" gear="26.0" ctrllimited="true" ctrlrange="-1 1"/>"""
        for s in seats
    )
    return f"""<mujoco model="omi_continuous_mujoco">
  <option timestep="0.02" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <light pos="{half:.2f} {half:.2f} 8" dir="0 0 -1" diffuse="0.86 0.87 0.92"/>
    <geom name="floor" type="plane" pos="{half:.2f} {half:.2f} 0" size="{half + 4.0:.2f} {half + 4.0:.2f} 0.1" rgba="0.97 0.97 0.99 1" friction="0.3 0.01 0.01"/>
    <geom name="border_n" type="box" pos="{half:.2f} -0.15 0.30" size="{half + 0.30:.2f} 0.15 0.30" rgba="0.43 0.46 0.59 1"/>
    <geom name="border_s" type="box" pos="{half:.2f} {s_f + 0.15:.2f} 0.30" size="{half + 0.30:.2f} 0.15 0.30" rgba="0.43 0.46 0.59 1"/>
    <geom name="border_w" type="box" pos="-0.15 {half:.2f} 0.30" size="0.15 {half + 0.30:.2f} 0.30" rgba="0.43 0.46 0.59 1"/>
    <geom name="border_e" type="box" pos="{s_f + 0.15:.2f} {half:.2f} 0.30" size="0.15 {half + 0.30:.2f} 0.30" rgba="0.43 0.46 0.59 1"/>
{wall_xml}
{body_xml}
  </worldbody>
  <actuator>
{act_xml}
  </actuator>
</mujoco>
"""


class MuJoCoTwinWorld(ProceduralGridWorld):
    """Exact continuous rigid-body MuJoCo twin sharing identical transformable stones, warmth trails, Energy Well & contact physics."""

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

    def _on_stones_changed(self) -> None:
        super()._on_stones_changed()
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
        ping_intensity: dict[str, float] | None = None,
        shape_actions: dict[str, bool] | None = None,
        attuned_ping: dict[str, bool] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
        _ = attuned_ping
        assert self.model is not None and self.data is not None
        self.step_count += 1
        p_map = pinged or {}
        pi_map = ping_intensity or {}
        sh_map = shape_actions or {}

        if self.outcome_cooldown > 0:
            self.outcome_cooldown -= 1
            self.last_fx = []
            if self.outcome_cooldown == 0:
                self.round_count += 1
                if self.rules.outcome and self.rules.outcome.get("kind") == "passage":
                    self.config.depth = self.depth + 1
                self.reset(seed=None)
            obs = {s: self.get_obs(s) for s in self.seats}
            zeros = {s: 0.0 for s in self.seats}
            return obs, zeros, False, False, self._build_info(ended=False)

        prev_pos = {s: self.pos_cont[s].copy() for s in self.seats}
        prev_tiles = {s: self.tile[s] for s in self.seats}
        ctrl_vec: dict[str, tuple[float, float]] = {}
        shaping: dict[str, bool] = {}
        braced: dict[str, bool] = {}
        stone_cost: dict[str, float] = {}
        pre_fx: list[dict[str, Any]] = []
        stones_changed = False

        for idx, s in enumerate(self.seats):
            if self.rules.dormant.get(s, False):
                fx, fy = 0.0, 0.0
                sh = False
            else:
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
                sh = _extract_shape_flag(raw, sh_map.get(s)) and (max(abs(fx), abs(fy)) >= 0.25)

            shaping[s] = sh
            if sh:
                sdx, sdy = _vec_to_cardinal((fx, fy), threshold=0.25)
                if self._apply_shape(s, sdx, sdy, stone_cost, pre_fx):
                    stones_changed = True
                ctrl_vec[s] = (0.0, 0.0)
                braced[s] = False
            else:
                # Check if pushing directly against an adjacent loose stone -> slide it cleanly!
                if max(abs(fx), abs(fy)) >= 0.45:
                    sdx, sdy = _vec_to_cardinal((fx, fy), threshold=0.45)
                    tx, ty = self.tile[s]
                    nx, ny = tx + sdx, ty + sdy
                    if (nx, ny) in self.stones:
                        dist_stone = math.hypot(
                            float(self.pos_cont[s][0]) - (nx + 0.5),
                            float(self.pos_cont[s][1]) - (ny + 0.5),
                        )
                        if dist_stone <= 1.08 and self._try_slide_stone(s, (nx, ny), sdx, sdy, pre_fx):
                            stones_changed = True
                ctrl_vec[s] = (fx, fy)
                braced[s] = (max(abs(fx), abs(fy)) < 0.25)

        if stones_changed:
            self._on_stones_changed()

        for idx, s in enumerate(self.seats):
            self.data.ctrl[idx * 2] = ctrl_vec[s][0]
            self.data.ctrl[idx * 2 + 1] = ctrl_vec[s][1]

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

        if self._tick_weather_and_trails(prev_tiles, pre_fx):
            self._on_stones_changed()

        peaceful_pts = [(nd.pos[0] + 0.5, nd.pos[1] + 0.5) for nd in self.nodes if nd.role == "well" and nd.active]
        if self.rules.passage_open:
            peaceful_pts.append((self.passage_pos[0] + 0.5, self.passage_pos[1] + 0.5))

        clash_pairs: list[tuple[str, str]] = []
        seats = list(self.seats)
        for i in range(len(seats)):
            for j in range(i + 1, len(seats)):
                sa, sb = seats[i], seats[j]
                dx = float(self.pos_cont[sb][0] - self.pos_cont[sa][0])
                dy = float(self.pos_cont[sb][1] - self.pos_cont[sa][1])
                dist = math.hypot(dx, dy)
                if dist <= 0.72:
                    if any(math.hypot(float(self.pos_cont[sa][0]) - px, float(self.pos_cont[sa][1]) - py) <= 1.15 for px, py in peaceful_pts):
                        continue
                    inv = 1.0 / max(1e-5, dist)
                    a_drive = ctrl_vec[sa][0] * (dx * inv) + ctrl_vec[sa][1] * (dy * inv)
                    b_drive = ctrl_vec[sb][0] * (-dx * inv) + ctrl_vec[sb][1] * (-dy * inv)
                    if a_drive > 0.35:
                        clash_pairs.append((sa, sb))
                    if b_drive > 0.35:
                        clash_pairs.append((sb, sa))

        return self._finalize_step(
            moved=moved,
            braced=braced,
            pinged=p_map,
            ping_intensity=pi_map,
            stone_cost=stone_cost,
            pre_fx=pre_fx,
            clash_pairs=clash_pairs,
        )
