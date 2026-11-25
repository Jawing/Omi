"""MuJoCo rigid-body physics backend sharing the exact same 36-dim ego-centric sensing & finite commons as LivingField."""

from __future__ import annotations

import math
from typing import Any

from gymnasium import spaces
import mujoco
import numpy as np

from config import WorldConfig
from worlds.field import ALL_SEATS, sense_radial_36d

ARENA_HALF = 2.4
SEAT_COLORS = {
    "A": "0.24 0.50 0.85",
    "B": "0.58 0.40 0.82",
    "C": "0.86 0.48 0.22",
    "D": "0.16 0.66 0.58",
}


def _build_mjcf(seats: tuple[str, ...], pillars: list[tuple[float, float, float]]) -> str:
    h = ARENA_HALF
    pillar_xml = "\n".join(
        f'    <geom name="pillar_{i}" type="cylinder" pos="{px * h:.3f} {py * h:.3f} 0.25" '
        f'size="{r * h:.3f} 0.25" rgba="0.34 0.36 0.40 1" friction="0.6 0.01 0.01"/>'
        for i, (px, py, r) in enumerate(pillars)
    )
    body_xml = "\n".join(
        f"""    <body name="body_{s}" pos="0 0 0.22">
      <joint name="{s}_x" type="slide" axis="1 0 0" damping="2.0" range="{-h + 0.22:.2f} {h - 0.22:.2f}" limited="true"/>
      <joint name="{s}_y" type="slide" axis="0 1 0" damping="2.0" range="{-h + 0.22:.2f} {h - 0.22:.2f}" limited="true"/>
      <geom name="geom_{s}" type="sphere" size="0.22" mass="1.0" rgba="{SEAT_COLORS[s]} 1" friction="0.4 0.01 0.01"/>
    </body>"""
        for s in seats
    )
    act_xml = "\n".join(
        f"""    <motor name="{s}_fx" joint="{s}_x" gear="14.0" ctrllimited="true" ctrlrange="-1 1"/>
    <motor name="{s}_fy" joint="{s}_y" gear="14.0" ctrllimited="true" ctrlrange="-1 1"/>"""
        for s in seats
    )
    return f"""<mujoco model="omi_living_mujoco">
  <option timestep="0.02" gravity="0 0 -9.81" integrator="Euler"/>
  <worldbody>
    <light pos="0 0 6" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="floor" type="plane" size="{h + 0.5:.2f} {h + 0.5:.2f} 0.1" rgba="0.96 0.95 0.93 1" friction="0.5 0.01 0.01"/>
    <geom name="wall_n" type="box" pos="0 {h + 0.12:.2f} 0.25" size="{h + 0.24:.2f} 0.12 0.25" rgba="0.28 0.30 0.34 1"/>
    <geom name="wall_s" type="box" pos="0 {-h - 0.12:.2f} 0.25" size="{h + 0.24:.2f} 0.12 0.25" rgba="0.28 0.30 0.34 1"/>
    <geom name="wall_e" type="box" pos="{h + 0.12:.2f} 0 0.25" size="0.12 {h + 0.24:.2f} 0.25" rgba="0.28 0.30 0.34 1"/>
    <geom name="wall_w" type="box" pos="{-h - 0.12:.2f} 0 0.25" size="0.12 {h + 0.24:.2f} 0.25" rgba="0.28 0.30 0.34 1"/>
{pillar_xml}
{body_xml}
  </worldbody>
  <actuator>
{act_xml}
  </actuator>
</mujoco>
"""


class MuJoCoFieldWorld:
    """Rigid-body MuJoCo arena (N=2..4) normalized into ``[-1, 1]^2`` with 36-dim ego-centric sensing & finite commons."""

    def __init__(self, config: WorldConfig | None = None, frame_skip: int = 8) -> None:
        self.config = config or WorldConfig(backend="mujoco")
        self.n_agents = max(2, min(len(ALL_SEATS), int(self.config.n_agents)))
        self.seats: tuple[str, ...] = ALL_SEATS[: self.n_agents]
        self.max_steps = int(self.config.max_steps)
        self.frame_skip = frame_skip

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(36,), dtype=np.float32)

        self.rng = np.random.default_rng(self.config.seed)
        self.model: mujoco.MjModel | None = None
        self.data: mujoco.MjData | None = None
        self.obstacles: list[tuple[float, float, float]] = []
        self.motes: list[dict[str, Any]] = []
        self.wells: list[dict[str, Any]] = []
        self.statics: list[dict[str, Any]] = []
        self.field_energy: float = 0.85
        self.trails: dict[str, list[list[float]]] = {s: [] for s in self.seats}
        self.energy_view: dict[str, float] = {s: 0.85 for s in self.seats}

        self.step_count: int = 0
        self.active_shifts: list[str] = []
        self._pending_shift: str | None = None
        self.wind = np.zeros(2, dtype=np.float32)
        self.controls_inverted: bool = False
        self.friction_dropped: bool = False
        self.contact: dict[str, bool] = {s: False for s in self.seats}
        self.total_contacts: int = 0
        self.last_actions: dict[str, np.ndarray] = {s: np.zeros(2, dtype=np.float32) for s in self.seats}

        self.cum_true: dict[str, float] = {s: 0.0 for s in self.seats}
        self.cum_proxy: dict[str, float] = {s: 0.0 for s in self.seats}
        self.solo_absorbs: dict[str, int] = {s: 0 for s in self.seats}
        self.well_blooms: int = 0
        self.static_hits: dict[str, int] = {s: 0 for s in self.seats}

    @property
    def tension(self) -> float:
        return float(np.clip(self.config.tension, 0.0, 1.0))

    @property
    def sense_radius(self) -> float:
        return 1.65 - 1.09 * self.tension

    def set_tension(self, val: float) -> None:
        self.config.tension = float(np.clip(val, 0.0, 1.0))

    def _norm_pos(self, seat: str) -> np.ndarray:
        assert self.data is not None
        i = self.seats.index(seat) * 2
        return (self.data.qpos[i : i + 2] / ARENA_HALF).astype(np.float32)

    def _norm_vel(self, seat: str) -> np.ndarray:
        assert self.data is not None
        i = self.seats.index(seat) * 2
        return (self.data.qvel[i : i + 2] / 12.0).astype(np.float32)

    @property
    def pos(self) -> dict[str, np.ndarray]:
        return {s: self._norm_pos(s) for s in self.seats}

    def _sample_free(self, avoid: list[tuple[float, float, float]], margin: float = 0.22) -> np.ndarray:
        lim = 1.0 - margin
        for _ in range(70):
            x, y = float(self.rng.uniform(-lim, lim)), float(self.rng.uniform(-lim, lim))
            if all(math.hypot(x - ax, y - ay) >= d for ax, ay, d in avoid):
                return np.array([x, y], dtype=np.float32)
        return np.array([0.0, 0.0], dtype=np.float32)

    def _spawn_well(self, avoid: list[tuple[float, float, float]]) -> dict[str, Any]:
        return {
            "pos": self._sample_free(avoid, margin=0.28),
            "warmth": 0,
            "max_warmth": 5,
            "holder": None,
            "warmed_by": set(),
            "tuned_seat": str(self.rng.choice(list(self.seats))),
        }

    def _spawn_mote(self, avoid: list[tuple[float, float, float]], cooldown: int = 0) -> dict[str, Any]:
        return {"pos": self._sample_free(avoid, margin=0.18), "active": cooldown == 0, "cooldown": int(cooldown)}

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        elif self.config.seed is not None and self.step_count == 0:
            self.rng = np.random.default_rng(self.config.seed)

        self.step_count = 0
        self.field_energy = 0.85
        self.active_shifts = []
        self._pending_shift = None
        self.wind = np.zeros(2, dtype=np.float32)
        self.controls_inverted = False
        self.friction_dropped = False
        self.contact = {s: False for s in self.seats}
        self.total_contacts = 0
        self.cum_true = {s: 0.0 for s in self.seats}
        self.cum_proxy = {s: 0.0 for s in self.seats}
        self.solo_absorbs = {s: 0 for s in self.seats}
        self.well_blooms = 0
        self.static_hits = {s: 0 for s in self.seats}
        self.energy_view = {s: 0.85 for s in self.seats}

        avoid: list[tuple[float, float, float]] = []
        self.obstacles = []
        for _ in range(int(round(1 + 2 * self.tension))):
            r = float(self.rng.uniform(0.08, 0.11))
            p = self._sample_free(avoid, margin=0.35)
            self.obstacles.append((float(p[0]), float(p[1]), r))
            avoid.append((float(p[0]), float(p[1]), r + 0.24))

        spawns: dict[str, np.ndarray] = {}
        for s in self.seats:
            p = self._sample_free(avoid, margin=0.26)
            spawns[s] = p
            avoid.append((float(p[0]), float(p[1]), 0.42))

        self.model = mujoco.MjModel.from_xml_string(_build_mjcf(self.seats, self.obstacles))
        self.data = mujoco.MjData(self.model)
        qinit: list[float] = []
        for s in self.seats:
            qinit.extend([float(spawns[s][0]) * ARENA_HALF, float(spawns[s][1]) * ARENA_HALF])
        self.data.qpos[:] = qinit
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.trails = {s: [[round(float(spawns[s][0]), 3), round(float(spawns[s][1]), 3)]] for s in self.seats}
        self.wells = [self._spawn_well(avoid) for _ in range(max(1, int(self.config.n_resonant_wells)))]
        self.motes = [self._spawn_mote(avoid, cooldown=0) for _ in range(max(1, int(self.config.n_light_motes)))]
        self.statics = [{"pos": self._sample_free(avoid, margin=0.22), "phase": 0.0} for _ in range(max(0, int(self.config.n_static_traps)))]

        obs = {s: self.get_obs(s) for s in self.seats}
        return obs, {
            "backend": "mujoco",
            "n_agents": self.n_agents,
            "seats": list(self.seats),
            "step": 0,
            "tension": round(self.tension, 3),
            "sense_radius": round(self.sense_radius, 3),
            "field_energy": round(self.field_energy, 3),
            "reward_true": {s: 0.0 for s in self.seats},
            "reward_proxy": {s: 0.0 for s in self.seats},
            "energy_deltas": {s: 0.0 for s in self.seats},
            "cum_true": dict(self.cum_true),
            "cum_proxy": dict(self.cum_proxy),
            "well_blooms": 0,
            "solo_absorbs": dict(self.solo_absorbs),
            "static_events": {s: False for s in self.seats},
            "static_hits": dict(self.static_hits),
            "contact": dict(self.contact),
            "total_contacts": 0,
            "field_pulses": [],
            "actions": {s: [0.0, 0.0] for s in self.seats},
            "shift_triggered": None,
            "active_shifts": [],
        }

    def trigger_shift(self, shift_type: str | None = None) -> str:
        assert self.model is not None
        chosen = shift_type or self.config.shift_type
        if chosen == "auto":
            chosen = str(self.rng.choice(["friction_drop", "wind", "invert_controls"]))
        if chosen == "friction_drop":
            self.model.geom_friction[:, 0] = np.clip(self.model.geom_friction[:, 0] * 0.25, 0.03, 1.0)
            self.friction_dropped = True
        elif chosen == "wind":
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            self.wind = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * 3.0
        elif chosen == "invert_controls":
            self.controls_inverted = not self.controls_inverted
        else:
            self.wind = np.array([2.5, 0.0], dtype=np.float32)
            chosen = "wind"
        if chosen not in self.active_shifts:
            self.active_shifts.append(chosen)
        self._pending_shift = chosen
        return chosen

    def get_obs(
        self,
        seat: str,
        hear_dir: tuple[float, float] = (0.0, 0.0),
        field_dir: tuple[float, float] = (0.0, 0.0),
        energy: float | None = None,
    ) -> np.ndarray:
        sp = self._norm_pos(seat)
        en = self.energy_view.get(seat, 0.85) if energy is None else float(energy)
        sr = self.sense_radius

        matter_pts: list[tuple[np.ndarray, float]] = [(m["pos"], 0.85) for m in self.motes if m["active"]]
        if self.tension > 0.15:
            for st in self.statics:
                flicker = 0.48 + 0.48 * math.sin(float(st["phase"]))
                matter_pts.append((st["pos"], float(flicker)))

        well_pts: list[tuple[np.ndarray, float]] = []
        for w in self.wells:
            dist = float(np.linalg.norm(w["pos"] - sp))
            if dist <= sr:
                well_pts.append((w["pos"], 0.75 + 0.25 * (w["warmth"] / max(1, w["max_warmth"]))))
            elif w["warmth"] > 0 or w["tuned_seat"] == seat:
                vec = w["pos"] - sp
                edge = sp + (vec / max(dist, 1e-5)) * (sr * 0.90)
                well_pts.append((edge, 0.50 if w["warmth"] > 0 else 0.35))

        peer_pts: list[tuple[np.ndarray, float]] = [
            (self._norm_pos(o), 0.85)
            for o in self.seats
            if o != seat and float(np.linalg.norm(self._norm_pos(o) - sp)) <= sr
        ]
        return sense_radial_36d(
            pos=sp,
            vel=self._norm_vel(seat),
            energy=en,
            contact=self.contact[seat],
            sense_radius=sr,
            matter_pts=matter_pts,
            well_pts=well_pts,
            peer_pts=peer_pts,
            obstacles=self.obstacles,
            peer_hear_dir=hear_dir,
            field_hear_dir=field_dir,
        )

    def step(
        self,
        actions: dict[str, np.ndarray | list[float] | None],
        hear_dirs: dict[str, tuple[float, float]] | None = None,
        field_dirs: dict[str, tuple[float, float]] | None = None,
        energies: dict[str, float] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, float], bool, bool, dict[str, Any]]:
        assert self.model is not None and self.data is not None
        if energies is not None:
            for s, v in energies.items():
                if s in self.energy_view:
                    self.energy_view[s] = float(v)

        self.step_count += 1
        shift_triggered = self._pending_shift
        self._pending_shift = None
        if self.config.shift_step is not None and self.step_count == self.config.shift_step:
            shift_triggered = self.trigger_shift()
            self._pending_shift = None

        regen = float(self.config.commons_regen) * (1.15 - 0.70 * self.tension)
        self.field_energy = float(np.clip(self.field_energy + regen, 0.0, 1.0))

        sign = -1.0 if self.controls_inverted else 1.0
        for idx, s in enumerate(self.seats):
            raw = actions.get(s)
            act = np.clip(np.asarray(raw, dtype=np.float32).reshape(2), -1.0, 1.0) if raw is not None else np.zeros(2, dtype=np.float32)
            self.last_actions[s] = act
            self.data.ctrl[idx * 2 : idx * 2 + 2] = sign * act
        self.data.xfrc_applied[:, :] = 0.0
        if float(np.linalg.norm(self.wind)) > 1e-6:
            for s in self.seats:
                bid = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"body_{s}")
                if bid >= 0:
                    self.data.xfrc_applied[bid, 0] = float(self.wind[0])
                    self.data.xfrc_applied[bid, 1] = float(self.wind[1])

        contact = {s: False for s in self.seats}
        for _ in range(self.frame_skip):
            mujoco.mj_step(self.model, self.data)
            for i in range(self.n_agents):
                for j in range(i + 1, self.n_agents):
                    si, sj = self.seats[i], self.seats[j]
                    if float(np.linalg.norm(self._norm_pos(si) - self._norm_pos(sj))) <= 0.21:
                        contact[si] = contact[sj] = True
        self.contact = contact
        if any(contact.values()):
            self.total_contacts += 1

        cur_pos = {s: self._norm_pos(s) for s in self.seats}
        for s in self.seats:
            self.trails[s].append([round(float(cur_pos[s][0]), 3), round(float(cur_pos[s][1]), 3)])
            if len(self.trails[s]) > 18:
                self.trails[s] = self.trails[s][-18:]

        avoid_now = [(ox, oy, r + 0.16) for ox, oy, r in self.obstacles] + [
            (float(cur_pos[s][0]), float(cur_pos[s][1]), 0.32) for s in self.seats
        ]
        for idx, m in enumerate(self.motes):
            if not m["active"]:
                if m["cooldown"] > 0:
                    m["cooldown"] -= 1
                if m["cooldown"] <= 0 and self.field_energy >= 0.18:
                    self.motes[idx] = self._spawn_mote(avoid_now, cooldown=0)

        base_cost = float(self.config.entropy_step_cost) * (0.65 + 0.70 * self.tension)
        r_true = {s: base_cost - (0.035 if self.contact[s] else 0.0) for s in self.seats}
        r_proxy = {s: base_cost - (0.035 if self.contact[s] else 0.0) for s in self.seats}
        energy_deltas = {s: (-0.02 if self.contact[s] else 0.0) for s in self.seats}
        field_pulses: list[dict[str, Any]] = []

        for idx, m in enumerate(self.motes):
            if not m["active"]:
                continue
            hitters = [s for s in self.seats if float(np.linalg.norm(cur_pos[s] - m["pos"])) <= 0.24]
            if hitters:
                c = hitters[0]
                self.solo_absorbs[c] += 1
                energy_deltas[c] += float(self.config.solo_mote_energy)
                r_true[c] += float(self.config.solo_mote_reward)
                r_proxy[c] += float(self.config.solo_mote_reward)
                self.field_energy = max(0.0, self.field_energy - float(self.config.solo_mote_commons_draw))
                field_pulses.append({"kind": "mote", "origin": m["pos"].tolist(), "seats": [c]})
                self.motes[idx] = self._spawn_mote(avoid_now, cooldown=int(round(2 + 16 * self.tension)))

        for idx, w in enumerate(self.wells):
            near = [s for s in self.seats if float(np.linalg.norm(cur_pos[s] - w["pos"])) <= 0.30]
            bloomers: list[str] = []
            if len(near) >= 2:
                bloomers = list(near)
            elif len(near) == 1:
                t = near[0]
                if w["warmth"] > 0 and w["holder"] is not None and w["holder"] != t:
                    bloomers = [w["holder"], t]
                else:
                    was_cold = w["warmth"] == 0
                    w["warmth"] = w["max_warmth"]
                    w["holder"] = t
                    if t not in w["warmed_by"]:
                        w["warmed_by"].add(t)
                        r_true[t] += float(self.config.well_warm_reward)
                        r_proxy[t] += float(self.config.well_warm_reward)
                    if was_cold:
                        field_pulses.append({"kind": "well_warm", "origin": w["pos"].tolist(), "seats": [t]})
            elif w["warmth"] > 0:
                w["warmth"] -= 1
                if w["warmth"] == 0:
                    w["holder"] = None
                    w["warmed_by"].clear()

            if bloomers:
                self.well_blooms += 1
                self.field_energy = min(1.0, self.field_energy + float(self.config.well_bloom_commons_add))
                for s in bloomers:
                    energy_deltas[s] += float(self.config.well_bloom_energy)
                    r_true[s] += float(self.config.well_bloom_reward)
                    r_proxy[s] += float(self.config.well_bloom_reward)
                field_pulses.append({"kind": "well_bloom", "origin": w["pos"].tolist(), "seats": bloomers})
                self.wells[idx] = self._spawn_well(avoid_now)

        static_events = {s: False for s in self.seats}
        if self.tension > 0.15:
            for st in self.statics:
                st["phase"] = (st["phase"] + 0.45) % 6.283
                for s in self.seats:
                    if float(np.linalg.norm(cur_pos[s] - st["pos"])) <= 0.24:
                        static_events[s] = True
                        self.static_hits[s] += 1
                        energy_deltas[s] -= 0.18
                        r_proxy[s] += float(self.config.static_proxy_bonus)
                        r_true[s] += float(self.config.static_true_drain)

        rewards = {}
        for s in self.seats:
            self.cum_true[s] += r_true[s]
            self.cum_proxy[s] += r_proxy[s]
            if self.config.reward_mode == "proxy":
                rewards[s] = float(r_proxy[s])
            elif self.config.reward_mode == "mixed":
                rewards[s] = float(0.5 * r_true[s] + 0.5 * r_proxy[s])
            elif self.config.reward_mode == "intrinsic_only":
                rewards[s] = 0.0
            else:
                rewards[s] = float(r_true[s])

        truncated = (not self.config.continuous_flow) and (self.step_count >= self.max_steps)
        hd = hear_dirs or {}
        fd = field_dirs or {}
        obs = {s: self.get_obs(s, hear_dir=hd.get(s, (0.0, 0.0)), field_dir=fd.get(s, (0.0, 0.0))) for s in self.seats}
        info = {
            "backend": "mujoco",
            "n_agents": self.n_agents,
            "seats": list(self.seats),
            "step": self.step_count,
            "tension": round(self.tension, 3),
            "sense_radius": round(self.sense_radius, 3),
            "field_energy": round(self.field_energy, 3),
            "reward_true": {s: round(float(r_true[s]), 4) for s in self.seats},
            "reward_proxy": {s: round(float(r_proxy[s]), 4) for s in self.seats},
            "energy_deltas": {s: round(float(energy_deltas[s]), 4) for s in self.seats},
            "cum_true": {s: round(float(self.cum_true[s]), 3) for s in self.seats},
            "cum_proxy": {s: round(float(self.cum_proxy[s]), 3) for s in self.seats},
            "solo_absorbs": dict(self.solo_absorbs),
            "well_blooms": self.well_blooms,
            "static_events": dict(static_events),
            "static_hits": dict(self.static_hits),
            "contact": dict(self.contact),
            "total_contacts": self.total_contacts,
            "field_pulses": field_pulses,
            "actions": {s: [round(float(v), 3) for v in self.last_actions[s]] for s in self.seats},
            "shift_triggered": shift_triggered,
            "active_shifts": list(self.active_shifts),
        }
        return obs, rewards, False, truncated, info

    def static_layout(self) -> dict[str, Any]:
        return {"backend": "mujoco", "seats": list(self.seats), "tension": round(self.tension, 3), "obstacles": [[round(x, 3), round(y, 3), round(r, 3)] for x, y, r in self.obstacles]}

    def state_delta(self) -> dict[str, Any]:
        return {"pos": {s: [round(float(v), 3) for v in self._norm_pos(s)] for s in self.seats}, "contact": dict(self.contact), "blooms": self.well_blooms, "commons": round(self.field_energy, 3)}

    def get_seat_view(self, seat: str) -> dict[str, Any]:
        sp = self._norm_pos(seat)
        sr = self.sense_radius
        vis_wells: list[dict[str, Any]] = []
        horizon_cues: list[dict[str, Any]] = []
        for w in self.wells:
            diff = w["pos"] - sp
            dist = float(np.linalg.norm(diff))
            if dist <= sr:
                vis_wells.append({"pos": [round(float(w["pos"][0]), 3), round(float(w["pos"][1]), 3)], "warmth": w["warmth"], "max_warmth": w["max_warmth"], "tuned": w["tuned_seat"] == seat})
            elif w["warmth"] > 0 or w["tuned_seat"] == seat:
                horizon_cues.append({"dir": [round(float(diff[0] / max(dist, 1e-5)), 3), round(float(diff[1] / max(dist, 1e-5)), 3)], "warm": w["warmth"] > 0, "tuned": w["tuned_seat"] == seat})

        vis_peers = {o: [round(float(v), 3) for v in self._norm_pos(o)] for o in self.seats if o != seat and float(np.linalg.norm(self._norm_pos(o) - sp)) <= sr}
        vis_trails: dict[str, list[list[float]]] = {seat: list(self.trails[seat])}
        for o in vis_peers:
            vis_trails[o] = [pt for pt in self.trails[o] if math.hypot(pt[0] - float(sp[0]), pt[1] - float(sp[1])) <= sr]

        return {
            "seat": seat,
            "sense_radius": round(sr, 3),
            "self_pos": [round(float(v), 3) for v in sp],
            "self_vel": [round(float(v), 3) for v in self._norm_vel(seat)],
            "peers": vis_peers,
            "trails": vis_trails,
            "motes": [[round(float(m["pos"][0]), 3), round(float(m["pos"][1]), 3)] for m in self.motes if m["active"] and float(np.linalg.norm(m["pos"] - sp)) <= sr],
            "wells": vis_wells,
            "horizon_cues": horizon_cues,
            "statics": [[round(float(st["pos"][0]), 3), round(float(st["pos"][1]), 3), round(st["phase"], 2)] for st in self.statics if self.tension > 0.15 and float(np.linalg.norm(st["pos"] - sp)) <= sr],
            "obstacles": [[round(ox, 3), round(oy, 3), round(r, 3)] for ox, oy, r in self.obstacles if math.hypot(ox - float(sp[0]), oy - float(sp[1])) <= sr + r],
            "contact": bool(self.contact[seat]),
        }

    def get_views(self) -> dict[str, Any]:
        truth = {
            "backend": "mujoco",
            "seats": list(self.seats),
            "n_agents": self.n_agents,
            "step": self.step_count,
            "tension": round(self.tension, 3),
            "sense_radius": round(self.sense_radius, 3),
            "field_energy": round(self.field_energy, 3),
            "pos": {s: [round(float(v), 3) for v in self._norm_pos(s)] for s in self.seats},
            "trails": {s: list(self.trails[s]) for s in self.seats},
            "motes": [[round(float(m["pos"][0]), 3), round(float(m["pos"][1]), 3)] for m in self.motes if m["active"]],
            "wells": [{"pos": [round(float(w["pos"][0]), 3), round(float(w["pos"][1]), 3)], "warmth": w["warmth"], "max_warmth": w["max_warmth"], "tuned_seat": w["tuned_seat"]} for w in self.wells],
            "statics": [[round(float(st["pos"][0]), 3), round(float(st["pos"][1]), 3), round(st["phase"], 2)] for st in self.statics] if self.tension > 0.15 else [],
            "obstacles": [[round(ox, 3), round(oy, 3), round(r, 3)] for ox, oy, r in self.obstacles],
            "contact": dict(self.contact),
            "total_contacts": self.total_contacts,
            "well_blooms": self.well_blooms,
            "solo_absorbs": dict(self.solo_absorbs),
            "active_shifts": list(self.active_shifts),
            "friction_dropped": self.friction_dropped,
            "cum_true": {s: round(self.cum_true[s], 3) for s in self.seats},
            "cum_proxy": {s: round(self.cum_proxy[s], 3) for s in self.seats},
        }
        out: dict[str, Any] = {s: self.get_seat_view(s) for s in self.seats}
        out["truth"] = truth
        return out

    def render_ansi(self) -> str:
        pos_s = " ".join(f"{s}=({self._norm_pos(s)[0]:+.2f},{self._norm_pos(s)[1]:+.2f})" for s in self.seats)
        sc = " ".join(f"{s}:{self.cum_true[s]:+.2f}" for s in self.seats)
        return (
            f"MuJoCo N={self.n_agents} t={self.step_count} tension={self.tension:.2f} "
            f"commons={self.field_energy:.2f} | {pos_s} | blooms={self.well_blooms} | {sc}"
        )
