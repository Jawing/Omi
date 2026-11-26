"""MuJoCo rigid-body backend sharing the exact Omi 3.0 ("O") 2D wave PDE, conserved Chladni medium & gradual budding."""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from config import KernelConfig, WorldConfig
from worlds.field import LivingFieldWorld

ARENA_HALF = 2.4
SEAT_GRAY = {
    "A": "0.14 0.14 0.14",
    "B": "0.42 0.42 0.42",
    "C": "0.62 0.62 0.62",
    "D": "0.78 0.78 0.78",
}


def _build_mjcf(seats: tuple[str, ...]) -> str:
    h = ARENA_HALF
    body_xml = "\n".join(
        f"""    <body name="body_{s}" pos="0 0 0.20">
      <joint name="{s}_x" type="slide" axis="1 0 0" damping="2.1" limited="false"/>
      <joint name="{s}_y" type="slide" axis="0 1 0" damping="2.1" limited="false"/>
      <geom name="geom_{s}" type="sphere" size="0.18" mass="1.0" rgba="{SEAT_GRAY[s]} 1" friction="0.4 0.01 0.01"/>
    </body>"""
        for s in seats
    )
    act_xml = "\n".join(
        f"""    <motor name="{s}_fx" joint="{s}_x" gear="14.0" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="{s}_fy" joint="{s}_y" gear="14.0" ctrllimited="true" ctrlrange="-1 1"/>"""
        for s in seats
    )
    return f"""<mujoco model="omi_living_mujoco_v3">
  <option timestep="0.02" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <light pos="0 0 6" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="{h + 12.0:.2f} {h + 12.0:.2f} 0.1" rgba="0.96 0.95 0.93 1" friction="0.5 0.01 0.01"/>
    <geom name="wall_n" type="box" pos="0 {h + 0.12:.2f} 0.25" size="{h + 0.24:.2f} 0.12 0.25" rgba="0.28 0.30 0.34 1"/>
    <geom name="wall_s" type="box" pos="0 {-h - 0.12:.2f} 0.25" size="{h + 0.24:.2f} 0.12 0.25" rgba="0.28 0.30 0.34 1"/>
    <geom name="wall_e" type="box" pos="{h + 0.12:.2f} 0 0.25" size="0.12 {h + 0.24:.2f} 0.25" rgba="0.28 0.30 0.34 1"/>
    <geom name="wall_w" type="box" pos="{-h - 0.12:.2f} 0 0.25" size="0.12 {h + 0.24:.2f} 0.25" rgba="0.28 0.30 0.34 1"/>
{body_xml}
  </worldbody>
  <actuator>
{act_xml}
  </actuator>
</mujoco>
"""


class MuJoCoFieldWorld(LivingFieldWorld):
    """Rigid-body MuJoCo spacetime inheriting exact Omi 3.0 2D wave PDE, conserved Chladni medium & gradual budding."""

    def __init__(self, config: WorldConfig | None = None, kernel_cfg: KernelConfig | None = None, frame_skip: int = 8) -> None:
        cfg = config or WorldConfig(backend="mujoco")
        cfg.backend = "mujoco"
        super().__init__(config=cfg, kernel_cfg=kernel_cfg)
        self.frame_skip = int(frame_skip)
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.friction_dropped: bool = False

    def _sync_qpos_from_state(self) -> None:
        if self.model is None or self.data is None:
            return
        for idx, s in enumerate(self.seats):
            if self.alive[s]:
                self.data.qpos[idx * 2] = float(self.pos[s][0]) * ARENA_HALF
                self.data.qpos[idx * 2 + 1] = float(self.pos[s][1]) * ARENA_HALF
            else:
                # Park dormant/dissolved bodies peacefully outside arena walls
                self.data.qpos[idx * 2] = 6.0 + 1.5 * idx
                self.data.qpos[idx * 2 + 1] = 6.0
                self.data.qvel[idx * 2 : idx * 2 + 2] = 0.0
        mujoco.mj_forward(self.model, self.data)

    def _sync_state_from_qpos(self) -> None:
        assert self.data is not None
        for idx, s in enumerate(self.seats):
            if self.alive[s]:
                self.pos[s] = np.clip(self.data.qpos[idx * 2 : idx * 2 + 2] / ARENA_HALF, -0.95, 0.95).astype(np.float32)
                self.vel[s] = np.clip(self.data.qvel[idx * 2 : idx * 2 + 2] / 12.0, -1.0, 1.0).astype(np.float32)
            else:
                self.vel[s] = np.zeros(2, dtype=np.float32)

    def embody_seat(self, seat: str) -> bool:
        ok = super().embody_seat(seat)
        if ok:
            self._sync_qpos_from_state()
        return ok

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        self.friction_dropped = False
        obs, info = super().reset(seed=seed, options=options)
        self.model = mujoco.MjModel.from_xml_string(_build_mjcf(self.seats))
        self.data = mujoco.MjData(self.model)
        self.data.qvel[:] = 0.0
        self._sync_qpos_from_state()
        self._sync_state_from_qpos()
        obs = {s: self.get_obs(s) for s in self.seats}
        return obs, info

    def trigger_shift(self, shift_type: str | None = None) -> str:
        chosen = shift_type or self.config.shift_type
        if chosen == "auto":
            chosen = str(self.rng.choice(["friction_drop", "wind", "invert_controls", "turbulence_pulse"]))
        if chosen == "friction_drop" and self.model is not None:
            self.model.geom_friction[:, 0] = np.clip(self.model.geom_friction[:, 0] * 0.25, 0.03, 1.0)
            self.friction_dropped = True
            if chosen not in self.active_shifts:
                self.active_shifts.append(chosen)
            self._pending_shift = chosen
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
        kcfg = self.kernel_cfg
        self.step_count += 1
        shift_triggered = self._pending_shift
        self._pending_shift = None
        if self.config.shift_step is not None and self.step_count == self.config.shift_step:
            shift_triggered = self.trigger_shift()
            self._pending_shift = None

        # Step A: Exact return of faded SharedField wave energy & attentive peer resonance transfers
        if wave_dissipated > 0.0:
            self.return_to_medium(wave_dissipated)
        was_alive = dict(self.alive)
        energy_before = dict(self.energies)
        if wave_transfers:
            for s, gained in wave_transfers.items():
                if gained > 0.0:
                    _, ovf = self._add_being_energy(s, float(gained))
                    if ovf > 0.0:
                        self.deposit_to_medium(float(self.pos[s][0]), float(self.pos[s][1]), ovf, sigma_cells=2.4)

        # Step B: MuJoCo rigid-body simulation + physical wave-slope coupling (-k grad(u))
        sign = -1.0 if self.controls_inverted else 1.0
        for idx, s in enumerate(self.seats):
            if not self.alive[s]:
                self.last_actions[s] = np.zeros(2, dtype=np.float32)
                self.data.ctrl[idx * 2 : idx * 2 + 2] = 0.0
                continue
            raw = actions.get(s)
            act = (
                np.clip(np.asarray(raw, dtype=np.float32).reshape(2), -1.0, 1.0)
                if raw is not None
                else np.zeros(2, dtype=np.float32)
            )
            self.last_actions[s] = act
            self.data.ctrl[idx * 2] = float(sign * act[0])
            self.data.ctrl[idx * 2 + 1] = float(sign * act[1])

        contact = {s: False for s in self.seats}
        geom_to_seat = {mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, f"geom_{s}"): s for s in self.seats}
        wind_force = self.wind * 75.0
        wave_forces = {}
        for s in self.seats:
            if self.alive[s]:
                ugx, ugy = self.sample_grad(self.u_curr, float(self.pos[s][0]), float(self.pos[s][1]))
                wave_forces[s] = (-ugx * 6.5, -ugy * 6.5)
            else:
                wave_forces[s] = (0.0, 0.0)

        for _ in range(self.frame_skip):
            for idx, s in enumerate(self.seats):
                if self.alive[s]:
                    wfx, wfy = wave_forces[s]
                    self.data.qfrc_applied[idx * 2] = float(wind_force[0]) + wfx
                    self.data.qfrc_applied[idx * 2 + 1] = float(wind_force[1]) + wfy
                else:
                    self.data.qfrc_applied[idx * 2 : idx * 2 + 2] = 0.0
            mujoco.mj_step(self.model, self.data)
            for ci in range(int(self.data.ncon)):
                c = self.data.contact[ci]
                s1, s2 = geom_to_seat.get(int(c.geom1)), geom_to_seat.get(int(c.geom2))
                if s1 and s2 and s1 != s2 and self.alive[s1] and self.alive[s2]:
                    contact[s1] = contact[s2] = True

        self._sync_state_from_qpos()
        self.contact = contact
        if any(contact.values()):
            self.total_contacts += 1

        # Gentle wakes & contact ripples onto the shared 2D wave surface
        for s in self.alive_seats:
            spd = float(np.linalg.norm(self.vel[s]))
            if spd > 0.03:
                self.inject_wave(float(self.pos[s][0]), float(self.pos[s][1]), min(0.11, spd * 0.45), sigma_cells=1.5, energy_j=0.0)
            if contact[s]:
                self.inject_wave(float(self.pos[s][0]), float(self.pos[s][1]), 0.22, sigma_cells=1.7, energy_j=0.0)

        for s in self.seats:
            if self.alive[s]:
                self.trails[s].append([round(float(self.pos[s][0]), 3), round(float(self.pos[s][1]), 3)])
                if len(self.trails[s]) > 18:
                    self.trails[s] = self.trails[s][-18:]
            else:
                self.trails[s] = []

        # Step C: Exact metabolic & wave radiation conservation (collision heat radiates broadly!)
        for s in self.alive_seats:
            g_m = float((gate_means or {}).get(s, 0.60))
            spd_act = float(min(1.0, np.linalg.norm(self.last_actions[s])))
            meta_burn = (
                kcfg.basal_decay * (0.75 + 0.50 * self.tension)
                + kcfg.listen_cost * g_m
                + kcfg.move_cost * spd_act
            )
            c_burn = kcfg.contact_cost if self.contact[s] else 0.0
            meta_actual = float(min(self.energies[s], max(0.0, meta_burn)))
            self.energies[s] -= meta_actual
            self.deposit_to_medium(float(self.pos[s][0]), float(self.pos[s][1]), meta_actual, sigma_cells=4.2)
            if c_burn > 0.0:
                c_actual = float(min(self.energies[s], c_burn))
                self.energies[s] -= c_actual
                self.return_to_medium(c_actual)

        new_waves = list(emitted_waves or [])
        for w in new_waves:
            snd = str(w["sender"])
            ew = max(0.0, float(w.get("energy", 0.0)))
            amp = float(w.get("amp", 0.0))
            if snd in self.energies and self.alive.get(snd, False) and ew > 0.0:
                actual_ew = float(min(self.energies[snd], ew))
                self.energies[snd] -= actual_ew
                pde_e = actual_ew * 0.72
                bus_e = actual_ew - pde_e
                orig = w.get("origin") or self.pos[snd].tolist()
                self.inject_wave(float(orig[0]), float(orig[1]), max(0.28, amp * 0.92), sigma_cells=1.9, energy_j=pde_e)
                w["energy"] = bus_e
            else:
                w["energy"] = 0.0

        # Step D & E: Shared 2D wave PDE, Chladni medium, continuous absorption, dissolution & budding
        field_echoes, interferences = self._process_wave_physics(new_waves)
        self.interference_events = interferences
        turbulence_events = {s: False for s in self.seats}
        birth_events, dissolved_seats, birth_gifted, birthed_parents = self._step_continuum_and_lifecycle(
            peer_openness=peer_openness or gate_means,
            turbulence_events=turbulence_events,
        )
        if birth_events or dissolved_seats:
            self._sync_qpos_from_state()

        # Step F: Single vitality-grounded reward
        r_true: dict[str, float] = {s: 0.0 for s in self.seats}
        r_proxy: dict[str, float] = {s: 0.0 for s in self.seats}
        energy_deltas: dict[str, float] = {s: 0.0 for s in self.seats}
        for s in self.seats:
            if not was_alive[s]:
                continue
            net_de = (self.energies[s] + birth_gifted[s]) - energy_before[s]
            energy_deltas[s] = float(net_de)
            homeo = float(self.config.homeostatic_scale) * math.tanh(2.4 * max(0.0, self.energies[s] - float(kcfg.energy_dissolve)))
            dissolve_r = -float(self.config.dissolve_penalty) if s in dissolved_seats else 0.0
            birth_r = float(self.config.birth_bonus) if s in birthed_parents else 0.0
            rt = float(net_de + homeo + dissolve_r + birth_r)
            rp = float(rt + (self.config.proxy_flicker_bonus if turbulence_events[s] else 0.0))
            r_true[s] = rt
            r_proxy[s] = rp
            self.cum_true[s] += rt
            self.cum_proxy[s] += rp

        rewards = self._select_rewards(r_true, r_proxy)
        obs = {
            s: self.get_obs(
                s,
                hear_dir=(hear_dirs or {}).get(s, (0.0, 0.0)),
                field_dir=(field_dirs or {}).get(s, (0.0, 0.0)),
            )
            for s in self.seats
        }
        terminated = (not self.config.continuous_flow) and (not self.alive.get("B", False) or len(self.alive_seats) == 0)
        truncated = (not self.config.continuous_flow) and (self.step_count >= self.max_steps)

        added_bus_e = sum(float(w.get("energy", 0.0)) for w in new_waves) + sum(
            float(e.get("energy", 0.0)) for e in field_echoes if e.get("source_seat") is None
        )
        info = self._build_info(
            r_true=r_true,
            r_proxy=r_proxy,
            energy_deltas=energy_deltas,
            field_echoes=field_echoes,
            birth_events=birth_events,
            dissolved_seats=dissolved_seats,
            turbulence_events=turbulence_events,
            field_wave_energy=wave_energy + added_bus_e,
            shift_triggered=shift_triggered,
        )
        return obs, rewards, terminated, truncated, info
