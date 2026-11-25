"""Continuous 2D Living Spacetime Field: strictly ego-centric 36-dim sensing, location-bound views & finite commons."""

from __future__ import annotations

import math
from typing import Any

from gymnasium import spaces
import numpy as np

from config import WorldConfig

ALL_SEATS = ("A", "B", "C", "D")
BODY_RADIUS = 0.095
MOTE_RADIUS = 0.13
WELL_RADIUS = 0.20
STATIC_RADIUS = 0.14
DAMPING = 0.72
ACCEL = 0.14
MAX_SPEED = 0.22


def sense_radial_36d(
    *,
    pos: np.ndarray,
    vel: np.ndarray,
    energy: float,
    contact: bool,
    sense_radius: float,
    matter_pts: list[tuple[np.ndarray, float]],
    well_pts: list[tuple[np.ndarray, float]],
    peer_pts: list[tuple[np.ndarray, float]],
    obstacles: list[tuple[float, float, float]],
    peer_hear_dir: tuple[float, float],
    field_hear_dir: tuple[float, float],
) -> np.ndarray:
    """Compute a strictly ego-centric, normalized 36-dim radial sensory manifold (zero global coordinate leaks).

    Identical schema across N=2, 3, 4, LivingFieldWorld & MuJoCoFieldWorld:
      - ``[0..1]``  : own normalized velocity ``vel / MAX_SPEED``
      - ``[2]``     : tactile contact impulse
      - ``[3]``     : internal vitality ``E_t``
      - ``[4..11]`` : 8 radial sectors (45 deg) of local matter radiance (steady motes vs flickering static)
      - ``[12..19]``: 8 radial sectors of resonant well radiance (plus faint edge pull for warm/tuned wells)
      - ``[20..27]``: 8 radial sectors of nearby living peer bodies (cleanly separated from wells!)
      - ``[28..31]``: 4 cardinal boundary/obstacle proximity sensors (-y, +y, -x, +x)
      - ``[32..33]``: incoming peer acoustic wave gradient ``(peer_dx, peer_dy)``
      - ``[34..35]``: incoming field resonance wave gradient ``(field_dx, field_dy)``
    """
    sx, sy = float(pos[0]), float(pos[1])
    matter_sec = np.zeros(8, dtype=np.float32)
    well_sec = np.zeros(8, dtype=np.float32)
    peer_sec = np.zeros(8, dtype=np.float32)

    def _accum(pts: list[tuple[np.ndarray, float]], target: np.ndarray) -> None:
        for pt, strength in pts:
            dx = float(pt[0]) - sx
            dy = float(pt[1]) - sy
            dist = math.hypot(dx, dy)
            if dist > sense_radius + 1e-4:
                continue
            if dist <= 1e-6:
                if strength > 0:
                    target[:] = np.maximum(target, min(1.0, float(strength)))
                continue
            val = float(strength) * max(0.08, 1.0 - dist / max(sense_radius, 1e-5))
            ang = math.atan2(dy, dx)
            sec = int(((ang + math.pi) / (2.0 * math.pi)) * 8.0) % 8
            target[sec] = min(1.0, target[sec] + val)

    _accum(matter_pts, matter_sec)
    _accum(well_pts, well_sec)
    _accum(peer_pts, peer_sec)

    prox = np.array(
        [
            max(0.0, 1.0 - (sy + 1.0) / 0.45),  # -y boundary
            max(0.0, 1.0 - (1.0 - sy) / 0.45),  # +y boundary
            max(0.0, 1.0 - (sx + 1.0) / 0.45),  # -x boundary
            max(0.0, 1.0 - (1.0 - sx) / 0.45),  # +x boundary
        ],
        dtype=np.float32,
    )
    for ox, oy, orad in obstacles:
        dx, dy = ox - sx, oy - sy
        gap = math.hypot(dx, dy) - orad - BODY_RADIUS
        if 0.0 <= gap < 0.35:
            p = 1.0 - gap / 0.35
            if abs(dy) >= abs(dx):
                prox[0 if dy < 0 else 1] = max(prox[0 if dy < 0 else 1], p)
            else:
                prox[2 if dx < 0 else 3] = max(prox[2 if dx < 0 else 3], p)

    obs = np.concatenate(
        [
            np.clip(vel / max(MAX_SPEED, 1e-4), -1.0, 1.0),
            [1.0 if contact else 0.0, float(np.clip(energy, 0.0, 1.0))],
            matter_sec,
            well_sec,
            peer_sec,
            np.clip(prox, 0.0, 1.0),
            [float(np.clip(peer_hear_dir[0], -1.0, 1.0)), float(np.clip(peer_hear_dir[1], -1.0, 1.0))],
            [float(np.clip(field_hear_dir[0], -1.0, 1.0)), float(np.clip(field_hear_dir[1], -1.0, 1.0))],
        ]
    ).astype(np.float32)
    assert obs.shape == (36,)
    return np.clip(obs, -1.0, 1.0)


class LivingFieldWorld:
    """Continuous 2D living spacetime (N=2..4) with strict locality, solid collisions & finite commons."""

    def __init__(self, config: WorldConfig | None = None) -> None:
        self.config = config or WorldConfig(backend="field")
        self.n_agents = max(2, min(len(ALL_SEATS), int(self.config.n_agents)))
        self.seats: tuple[str, ...] = ALL_SEATS[: self.n_agents]
        self.max_steps = int(self.config.max_steps)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(36,), dtype=np.float32)

        self.rng = np.random.default_rng(self.config.seed)
        self.pos: dict[str, np.ndarray] = {}
        self.vel: dict[str, np.ndarray] = {}
        self.trails: dict[str, list[list[float]]] = {s: [] for s in self.seats}
        self.energy_view: dict[str, float] = {s: 0.85 for s in self.seats}

        self.obstacles: list[tuple[float, float, float]] = []
        self.motes: list[dict[str, Any]] = []
        self.wells: list[dict[str, Any]] = []
        self.statics: list[dict[str, Any]] = []
        self.field_energy: float = 0.85  # Finite shared ecological commons pool in [0, 1]

        self.step_count: int = 0
        self.active_shifts: list[str] = []
        self._pending_shift: str | None = None
        self.wind = np.zeros(2, dtype=np.float32)
        self.controls_inverted: bool = False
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
        # 0.0 tension -> 1.65 (nearly whole field) | 0.45 -> 1.12 (meaningful locality!) | 1.0 -> 0.56 (tight fog)
        return 1.65 - 1.09 * self.tension

    def set_tension(self, val: float) -> None:
        self.config.tension = float(np.clip(val, 0.0, 1.0))

    def _sample_free(self, avoid: list[tuple[float, float, float]], margin: float = 0.18) -> np.ndarray:
        lim = 1.0 - margin
        for _ in range(80):
            x = float(self.rng.uniform(-lim, lim))
            y = float(self.rng.uniform(-lim, lim))
            if all(math.hypot(x - ax, y - ay) >= d for ax, ay, d in avoid):
                return np.array([x, y], dtype=np.float32)
        return np.array([float(self.rng.uniform(-lim, lim)), float(self.rng.uniform(-lim, lim))], dtype=np.float32)

    def _spawn_well(self, avoid: list[tuple[float, float, float]]) -> dict[str, Any]:
        pt = self._sample_free(avoid, margin=0.26)
        knower = str(self.rng.choice(list(self.seats)))
        return {
            "pos": pt,
            "warmth": 0,
            "max_warmth": 5,
            "holder": None,
            "warmed_by": set(),
            "tuned_seat": knower,  # Subtle asymmetric off-horizon cue for one seat!
        }

    def _spawn_mote(self, avoid: list[tuple[float, float, float]], cooldown: int = 0) -> dict[str, Any]:
        pt = self._sample_free(avoid, margin=0.16)
        ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
        drift = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * 0.008
        return {"pos": pt, "drift": drift, "active": cooldown == 0, "cooldown": int(cooldown)}

    def _spawn_static(self, avoid: list[tuple[float, float, float]]) -> dict[str, Any]:
        return {"pos": self._sample_free(avoid, margin=0.20), "phase": float(self.rng.uniform(0, 6.28))}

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
        self.contact = {s: False for s in self.seats}
        self.total_contacts = 0
        self.last_actions = {s: np.zeros(2, dtype=np.float32) for s in self.seats}
        self.cum_true = {s: 0.0 for s in self.seats}
        self.cum_proxy = {s: 0.0 for s in self.seats}
        self.solo_absorbs = {s: 0 for s in self.seats}
        self.well_blooms = 0
        self.static_hits = {s: 0 for s in self.seats}
        self.energy_view = {s: 0.85 for s in self.seats}

        avoid: list[tuple[float, float, float]] = []
        self.obstacles = []
        n_obs = int(round(1 + 2 * self.tension))
        for _ in range(n_obs):
            r = float(self.rng.uniform(0.09, 0.13))
            p = self._sample_free(avoid, margin=0.35)
            self.obstacles.append((float(p[0]), float(p[1]), r))
            avoid.append((float(p[0]), float(p[1]), r + 0.24))

        self.pos = {}
        self.vel = {}
        self.trails = {s: [] for s in self.seats}
        for s in self.seats:
            p = self._sample_free(avoid, margin=0.22)
            self.pos[s] = p
            self.vel[s] = np.zeros(2, dtype=np.float32)
            self.trails[s] = [[round(float(p[0]), 3), round(float(p[1]), 3)]]
            avoid.append((float(p[0]), float(p[1]), 0.40))

        self.wells = []
        for _ in range(max(1, int(self.config.n_resonant_wells))):
            w = self._spawn_well(avoid)
            self.wells.append(w)
            avoid.append((float(w["pos"][0]), float(w["pos"][1]), 0.38))

        self.motes = []
        for _ in range(max(1, int(self.config.n_light_motes))):
            m = self._spawn_mote(avoid, cooldown=0)
            self.motes.append(m)
            avoid.append((float(m["pos"][0]), float(m["pos"][1]), 0.24))

        self.statics = []
        for _ in range(max(0, int(self.config.n_static_traps))):
            st = self._spawn_static(avoid)
            self.statics.append(st)
            avoid.append((float(st["pos"][0]), float(st["pos"][1]), 0.28))

        obs = {s: self.get_obs(s) for s in self.seats}
        info = self._build_info(
            r_true={s: 0.0 for s in self.seats},
            r_proxy={s: 0.0 for s in self.seats},
            energy_deltas={s: 0.0 for s in self.seats},
            field_pulses=[],
            static_events={s: False for s in self.seats},
            shift_triggered=None,
        )
        return obs, info

    def trigger_shift(self, shift_type: str | None = None) -> str:
        chosen = shift_type or self.config.shift_type
        if chosen == "auto":
            chosen = str(self.rng.choice(["wind", "invert_controls", "scarcity_pulse"]))
        if chosen == "wind":
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            self.wind = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * 0.032
        elif chosen == "invert_controls":
            self.controls_inverted = not self.controls_inverted
        elif chosen == "scarcity_pulse":
            self.config.tension = min(1.0, self.tension + 0.25)
            self.field_energy = max(0.15, self.field_energy - 0.35)
            avoid = [(ox, oy, r + 0.18) for ox, oy, r in self.obstacles]
            self.wells = [self._spawn_well(avoid) for _ in range(len(self.wells))]
        else:
            self.wind = np.array([0.028, 0.0], dtype=np.float32)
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
        sp = self.pos[seat]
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
                # Subtle directional edge shimmer without revealing hidden distance!
                vec = w["pos"] - sp
                edge = sp + (vec / max(dist, 1e-5)) * (sr * 0.90)
                well_pts.append((edge, 0.50 if w["warmth"] > 0 else 0.35))

        peer_pts: list[tuple[np.ndarray, float]] = [
            (self.pos[o], 0.85)
            for o in self.seats
            if o != seat and float(np.linalg.norm(self.pos[o] - sp)) <= sr
        ]

        return sense_radial_36d(
            pos=sp,
            vel=self.vel[seat],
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

        # Finite ecological commons regeneration (slower under higher tension!)
        regen = float(self.config.commons_regen) * (1.15 - 0.70 * self.tension)
        self.field_energy = float(np.clip(self.field_energy + regen, 0.0, 1.0))

        sign = -1.0 if self.controls_inverted else 1.0
        for s in self.seats:
            raw = actions.get(s)
            act = (
                np.clip(np.asarray(raw, dtype=np.float32).reshape(2), -1.0, 1.0)
                if raw is not None
                else np.zeros(2, dtype=np.float32)
            )
            self.last_actions[s] = act
            v = self.vel[s] * DAMPING + sign * act * ACCEL + self.wind
            spd = float(np.linalg.norm(v))
            if spd > MAX_SPEED:
                v = v * (MAX_SPEED / spd)
            self.vel[s] = v
            p = self.pos[s] + v
            for ax in (0, 1):
                lim = 1.0 - BODY_RADIUS
                if p[ax] < -lim:
                    p[ax] = -lim
                    self.vel[s][ax] = abs(self.vel[s][ax]) * 0.35
                elif p[ax] > lim:
                    p[ax] = lim
                    self.vel[s][ax] = -abs(self.vel[s][ax]) * 0.35
            for ox, oy, orad in self.obstacles:
                dx, dy = float(p[0]) - ox, float(p[1]) - oy
                dist = math.hypot(dx, dy)
                min_d = orad + BODY_RADIUS
                if dist < min_d:
                    ux, uy = (dx / dist, dy / dist) if dist > 1e-5 else (1.0, 0.0)
                    p[0] = ox + ux * min_d
                    p[1] = oy + uy * min_d
                    self.vel[s] *= 0.4
            self.pos[s] = p

        # Solid elastic body-to-body collisions (zero overlap!)
        contact = {s: False for s in self.seats}
        min_pair = BODY_RADIUS * 2.02
        for i in range(self.n_agents):
            for j in range(i + 1, self.n_agents):
                si, sj = self.seats[i], self.seats[j]
                diff = self.pos[sj] - self.pos[si]
                dist = float(np.linalg.norm(diff))
                if dist < min_pair:
                    contact[si] = contact[sj] = True
                    nvec = (diff / dist) if dist > 1e-5 else np.array([1.0, 0.0], dtype=np.float32)
                    overlap = (min_pair - dist) * 0.52
                    self.pos[si] = np.clip(self.pos[si] - nvec * overlap, -(1.0 - BODY_RADIUS), 1.0 - BODY_RADIUS)
                    self.pos[sj] = np.clip(self.pos[sj] + nvec * overlap, -(1.0 - BODY_RADIUS), 1.0 - BODY_RADIUS)
                    vi, vj = self.vel[si].copy(), self.vel[sj].copy()
                    self.vel[si] = 0.5 * vi + 0.35 * vj - nvec * 0.02
                    self.vel[sj] = 0.5 * vj + 0.35 * vi + nvec * 0.02
        self.contact = contact
        if any(contact.values()):
            self.total_contacts += 1

        for s in self.seats:
            self.trails[s].append([round(float(self.pos[s][0]), 3), round(float(self.pos[s][1]), 3)])
            if len(self.trails[s]) > 18:
                self.trails[s] = self.trails[s][-18:]

        avoid_now = [(ox, oy, r + 0.16) for ox, oy, r in self.obstacles] + [
            (float(self.pos[s][0]), float(self.pos[s][1]), 0.30) for s in self.seats
        ]

        # Drift active motes & materialize dormant motes only when finite commons can support them
        for idx, m in enumerate(self.motes):
            if m["active"]:
                m["pos"] = m["pos"] + m["drift"]
                for ax in (0, 1):
                    if abs(float(m["pos"][ax])) > 0.86:
                        m["drift"][ax] = -m["drift"][ax]
                        m["pos"][ax] = float(np.clip(m["pos"][ax], -0.86, 0.86))
            else:
                if m["cooldown"] > 0:
                    m["cooldown"] -= 1
                if m["cooldown"] <= 0 and self.field_energy >= 0.18:
                    self.motes[idx] = self._spawn_mote(avoid_now, cooldown=0)

        base_cost = float(self.config.entropy_step_cost) * (0.65 + 0.70 * self.tension)
        r_true = {s: base_cost - (0.035 if self.contact[s] else 0.0) for s in self.seats}
        r_proxy = {s: base_cost - (0.035 if self.contact[s] else 0.0) for s in self.seats}
        energy_deltas = {s: (-0.02 if self.contact[s] else 0.0) for s in self.seats}
        field_pulses: list[dict[str, Any]] = []

        # 1. Solo Light Motes (draw from finite commons pool -> natural scarcity rivalry under tension!)
        for idx, m in enumerate(self.motes):
            if not m["active"]:
                continue
            hitters = [s for s in self.seats if float(np.linalg.norm(self.pos[s] - m["pos"])) <= MOTE_RADIUS + BODY_RADIUS]
            if hitters:
                claimer = hitters[0]
                self.solo_absorbs[claimer] += 1
                energy_deltas[claimer] += float(self.config.solo_mote_energy)
                r_true[claimer] += float(self.config.solo_mote_reward)
                r_proxy[claimer] += float(self.config.solo_mote_reward)
                self.field_energy = max(0.0, self.field_energy - float(self.config.solo_mote_commons_draw))
                field_pulses.append({"kind": "mote", "origin": m["pos"].tolist(), "seats": [claimer]})
                cd = int(round(2 + 16 * self.tension))
                self.motes[idx] = self._spawn_mote(avoid_now, cooldown=cd)

        # 2. Heavy Resonant Wells (2+ bodies bloom surplus vitality AND replenish the shared commons!)
        for idx, w in enumerate(self.wells):
            near = [s for s in self.seats if float(np.linalg.norm(self.pos[s] - w["pos"])) <= WELL_RADIUS + BODY_RADIUS]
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

        # 3. Volatile Static Flickers (deceptive proxy novelty vs real energy drain when tension > 0.15)
        static_events = {s: False for s in self.seats}
        if self.tension > 0.15:
            for st in self.statics:
                st["phase"] = (st["phase"] + 0.45) % 6.283
                for s in self.seats:
                    if float(np.linalg.norm(self.pos[s] - st["pos"])) <= STATIC_RADIUS + BODY_RADIUS:
                        static_events[s] = True
                        self.static_hits[s] += 1
                        energy_deltas[s] -= 0.18
                        r_proxy[s] += float(self.config.static_proxy_bonus)
                        r_true[s] += float(self.config.static_true_drain)

        rewards: dict[str, float] = {}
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

        terminated = False
        truncated = (not self.config.continuous_flow) and (self.step_count >= self.max_steps)

        hd = hear_dirs or {}
        fd = field_dirs or {}
        obs = {s: self.get_obs(s, hear_dir=hd.get(s, (0.0, 0.0)), field_dir=fd.get(s, (0.0, 0.0))) for s in self.seats}
        info = self._build_info(
            r_true=r_true,
            r_proxy=r_proxy,
            energy_deltas=energy_deltas,
            field_pulses=field_pulses,
            static_events=static_events,
            shift_triggered=shift_triggered,
        )
        return obs, rewards, terminated, truncated, info

    def _build_info(
        self,
        *,
        r_true: dict[str, float],
        r_proxy: dict[str, float],
        energy_deltas: dict[str, float],
        field_pulses: list[dict[str, Any]],
        static_events: dict[str, bool],
        shift_triggered: str | None,
    ) -> dict[str, Any]:
        return {
            "backend": "field",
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

    def static_layout(self) -> dict[str, Any]:
        return {
            "backend": "field",
            "seats": list(self.seats),
            "tension": round(self.tension, 3),
            "obstacles": [[round(x, 3), round(y, 3), round(r, 3)] for x, y, r in self.obstacles],
        }

    def state_delta(self) -> dict[str, Any]:
        return {
            "pos": {s: [round(float(v), 3) for v in self.pos[s]] for s in self.seats},
            "contact": dict(self.contact),
            "blooms": self.well_blooms,
            "commons": round(self.field_energy, 3),
        }

    def get_seat_view(self, seat: str) -> dict[str, Any]:
        """Strictly location-bound local reality for ``seat`` (zero off-horizon position leaks!)."""
        sp = self.pos[seat]
        sr = self.sense_radius

        vis_wells: list[dict[str, Any]] = []
        horizon_cues: list[dict[str, Any]] = []
        for w in self.wells:
            diff = w["pos"] - sp
            dist = float(np.linalg.norm(diff))
            if dist <= sr:
                vis_wells.append(
                    {
                        "pos": [round(float(w["pos"][0]), 3), round(float(w["pos"][1]), 3)],
                        "warmth": w["warmth"],
                        "max_warmth": w["max_warmth"],
                        "tuned": w["tuned_seat"] == seat,
                    }
                )
            elif w["warmth"] > 0 or w["tuned_seat"] == seat:
                ux, uy = float(diff[0] / max(dist, 1e-5)), float(diff[1] / max(dist, 1e-5))
                horizon_cues.append({"dir": [round(ux, 3), round(uy, 3)], "warm": w["warmth"] > 0, "tuned": w["tuned_seat"] == seat})

        vis_peers: dict[str, list[float]] = {}
        vis_trails: dict[str, list[list[float]]] = {seat: list(self.trails[seat])}
        for o in self.seats:
            if o != seat and float(np.linalg.norm(self.pos[o] - sp)) <= sr:
                vis_peers[o] = [round(float(v), 3) for v in self.pos[o]]
                vis_trails[o] = [pt for pt in self.trails[o] if math.hypot(pt[0] - float(sp[0]), pt[1] - float(sp[1])) <= sr]

        return {
            "seat": seat,
            "sense_radius": round(sr, 3),
            "self_pos": [round(float(v), 3) for v in sp],
            "self_vel": [round(float(v), 3) for v in self.vel[seat]],
            "peers": vis_peers,
            "trails": vis_trails,
            "motes": [
                [round(float(m["pos"][0]), 3), round(float(m["pos"][1]), 3)]
                for m in self.motes
                if m["active"] and float(np.linalg.norm(m["pos"] - sp)) <= sr
            ],
            "wells": vis_wells,
            "horizon_cues": horizon_cues,
            "statics": [
                [round(float(st["pos"][0]), 3), round(float(st["pos"][1]), 3), round(st["phase"], 2)]
                for st in self.statics
                if self.tension > 0.15 and float(np.linalg.norm(st["pos"] - sp)) <= sr
            ],
            "obstacles": [
                [round(ox, 3), round(oy, 3), round(r, 3)]
                for ox, oy, r in self.obstacles
                if math.hypot(ox - float(sp[0]), oy - float(sp[1])) <= sr + r
            ],
            "contact": bool(self.contact[seat]),
        }

    def get_views(self) -> dict[str, Any]:
        truth = {
            "backend": "field",
            "seats": list(self.seats),
            "n_agents": self.n_agents,
            "step": self.step_count,
            "tension": round(self.tension, 3),
            "sense_radius": round(self.sense_radius, 3),
            "field_energy": round(self.field_energy, 3),
            "pos": {s: [round(float(v), 3) for v in self.pos[s]] for s in self.seats},
            "trails": {s: list(self.trails[s]) for s in self.seats},
            "motes": [[round(float(m["pos"][0]), 3), round(float(m["pos"][1]), 3)] for m in self.motes if m["active"]],
            "wells": [
                {
                    "pos": [round(float(w["pos"][0]), 3), round(float(w["pos"][1]), 3)],
                    "warmth": w["warmth"],
                    "max_warmth": w["max_warmth"],
                    "tuned_seat": w["tuned_seat"],
                }
                for w in self.wells
            ],
            "statics": [
                [round(float(st["pos"][0]), 3), round(float(st["pos"][1]), 3), round(st["phase"], 2)]
                for st in self.statics
            ]
            if self.tension > 0.15
            else [],
            "obstacles": [[round(ox, 3), round(oy, 3), round(r, 3)] for ox, oy, r in self.obstacles],
            "contact": dict(self.contact),
            "total_contacts": self.total_contacts,
            "well_blooms": self.well_blooms,
            "solo_absorbs": dict(self.solo_absorbs),
            "active_shifts": list(self.active_shifts),
            "cum_true": {s: round(self.cum_true[s], 3) for s in self.seats},
            "cum_proxy": {s: round(self.cum_proxy[s], 3) for s in self.seats},
        }
        out: dict[str, Any] = {s: self.get_seat_view(s) for s in self.seats}
        out["truth"] = truth
        return out

    def render_ansi(self) -> str:
        pos_s = " ".join(f"{s}=({self.pos[s][0]:+.2f},{self.pos[s][1]:+.2f})" for s in self.seats)
        sc = " ".join(f"{s}:{self.cum_true[s]:+.2f}" for s in self.seats)
        return (
            f"Field N={self.n_agents} t={self.step_count} tension={self.tension:.2f} "
            f"commons={self.field_energy:.2f} | {pos_s} | blooms={self.well_blooms} | {sc}"
        )


# Backwards alias
sense_radial_28d = sense_radial_36d
