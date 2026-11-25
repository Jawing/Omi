"""Continuous 2D Living Spacetime Field: raw ego-centric radial sensing, solid bodies, solo motes & coupled wells."""

from __future__ import annotations

import math
from typing import Any

from gymnasium import spaces
import numpy as np

from config import WorldConfig

ALL_SEATS = ("A", "B", "C")
BODY_RADIUS = 0.095
MOTE_RADIUS = 0.13
WELL_RADIUS = 0.20
STATIC_RADIUS = 0.14
DAMPING = 0.72
ACCEL = 0.14
MAX_SPEED = 0.22


def sense_radial_28d(
    *,
    pos: np.ndarray,
    vel: np.ndarray,
    energy: float,
    contact: bool,
    sense_radius: float,
    matter_pts: list[tuple[np.ndarray, float]],
    coupled_pts: list[tuple[np.ndarray, float]],
    obstacles: list[tuple[float, float, float]],
    hear_dir: tuple[float, float],
) -> np.ndarray:
    """Compute a strictly local, unlabeled 28-dim ego-centric radial sensory field.

    Zero pre-named entity cheat sheets (works identically for N=2, N=3, Field & MuJoCo):
      - ``[0..1]``: own velocity normalized
      - ``[2..3]``: own position in ``[-1, 1]^2``
      - ``[4]``   : tactile contact impulse
      - ``[5]``   : internal vitality ``E_t``
      - ``[6..13]`` : 8 radial sectors (45 deg) of local matter/energy radiance
      - ``[14..21]``: 8 radial sectors (45 deg) of coupled resonance & peer physical presence
      - ``[22..25]``: 4 cardinal boundary/obstacle proximity sensors (N, S, W, E)
      - ``[26..27]``: incoming acoustic wave gradient ``(hear_dx, hear_dy)``
    """
    sx, sy = float(pos[0]), float(pos[1])
    matter_sec = np.zeros(8, dtype=np.float32)
    coupled_sec = np.zeros(8, dtype=np.float32)

    def _accum(pts: list[tuple[np.ndarray, float]], target: np.ndarray) -> None:
        for pt, strength in pts:
            dx = float(pt[0]) - sx
            dy = float(pt[1]) - sy
            dist = math.hypot(dx, dy)
            if dist > sense_radius or dist < 1e-6:
                if dist <= 1e-6 and strength > 0:
                    target[:] = np.maximum(target, min(1.0, strength))
                continue
            val = float(strength) * max(0.05, 1.0 - dist / max(sense_radius, 1e-5))
            ang = math.atan2(dy, dx)
            sec = int(((ang + math.pi) / (2.0 * math.pi)) * 8.0) % 8
            target[sec] = min(1.0, target[sec] + val)

    _accum(matter_pts, matter_sec)
    _accum(coupled_pts, coupled_sec)

    # 4 cardinal wall/obstacle proximity sensors (Up=+y in math? Keep consistent screen coords: y down on field, y up on MuJoCo handled uniformly!)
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
            np.clip(pos, -1.0, 1.0),
            [1.0 if contact else 0.0, float(np.clip(energy, 0.0, 1.0))],
            matter_sec,
            coupled_sec,
            np.clip(prox, 0.0, 1.0),
            [float(np.clip(hear_dir[0], -1.0, 1.0)), float(np.clip(hear_dir[1], -1.0, 1.0))],
        ]
    ).astype(np.float32)
    assert obs.shape == (28,)
    return np.clip(obs, -1.0, 1.0)


class LivingFieldWorld:
    """Continuous 2D living spacetime field with solid collisions, motes, resonant wells & smooth tension."""

    def __init__(self, config: WorldConfig | None = None) -> None:
        self.config = config or WorldConfig(backend="field")
        self.n_agents = 3 if int(self.config.n_agents) >= 3 else 2
        self.seats: tuple[str, ...] = ALL_SEATS[: self.n_agents]
        self.max_steps = int(self.config.max_steps)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(28,), dtype=np.float32)

        self.rng = np.random.default_rng(self.config.seed)
        self.pos: dict[str, np.ndarray] = {}
        self.vel: dict[str, np.ndarray] = {}
        self.trails: dict[str, list[list[float]]] = {s: [] for s in self.seats}
        self.energy_view: dict[str, float] = {s: 0.85 for s in self.seats}

        self.obstacles: list[tuple[float, float, float]] = []
        self.motes: list[dict[str, Any]] = []
        self.wells: list[dict[str, Any]] = []
        self.statics: list[dict[str, Any]] = []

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
        return 1.65 - 1.08 * self.tension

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
            "tuned_seat": knower,  # Under tension, one seat senses this well's faint harmonic further away
        }

    def _spawn_mote(self, avoid: list[tuple[float, float, float]]) -> dict[str, Any]:
        pt = self._sample_free(avoid, margin=0.16)
        ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
        drift = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * 0.008
        return {"pos": pt, "drift": drift}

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
            avoid.append((float(p[0]), float(p[1]), r + 0.25))

        self.pos = {}
        self.vel = {}
        self.trails = {s: [] for s in self.seats}
        for s in self.seats:
            p = self._sample_free(avoid, margin=0.22)
            self.pos[s] = p
            self.vel[s] = np.zeros(2, dtype=np.float32)
            self.trails[s] = [[round(float(p[0]), 3), round(float(p[1]), 3)]]
            avoid.append((float(p[0]), float(p[1]), 0.42))

        self.wells = []
        for _ in range(max(1, int(self.config.n_resonant_wells))):
            w = self._spawn_well(avoid)
            self.wells.append(w)
            avoid.append((float(w["pos"][0]), float(w["pos"][1]), 0.40))

        self.motes = []
        for _ in range(max(1, int(self.config.n_light_motes))):
            m = self._spawn_mote(avoid)
            self.motes.append(m)
            avoid.append((float(m["pos"][0]), float(m["pos"][1]), 0.25))

        self.statics = []
        for _ in range(max(0, int(self.config.n_static_traps))):
            st = self._spawn_static(avoid)
            self.statics.append(st)
            avoid.append((float(st["pos"][0]), float(st["pos"][1]), 0.30))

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
            avoid = [(ox, oy, r + 0.18) for ox, oy, r in self.obstacles]
            self.wells = [self._spawn_well(avoid) for _ in range(len(self.wells))]
        else:
            self.wind = np.array([0.028, 0.0], dtype=np.float32)
            chosen = "wind"

        if chosen not in self.active_shifts:
            self.active_shifts.append(chosen)
        self._pending_shift = chosen
        return chosen

    def _well_visible_to(self, seat: str, w: dict[str, Any]) -> bool:
        d = float(np.linalg.norm(self.pos[seat] - w["pos"]))
        if d <= self.sense_radius:
            return True
        if w["warmth"] > 0 and d <= self.sense_radius * 1.65:
            return True
        # Under tension, the well's tuned seat can sense it subtly across the field (asymmetric info!)
        return bool(w["tuned_seat"] == seat)

    def get_obs(
        self,
        seat: str,
        hear_dir: tuple[float, float] = (0.0, 0.0),
        energy: float | None = None,
    ) -> np.ndarray:
        sp = self.pos[seat]
        en = self.energy_view.get(seat, 0.85) if energy is None else float(energy)
        sr = self.sense_radius

        matter_pts: list[tuple[np.ndarray, float]] = [(m["pos"], 0.85) for m in self.motes]
        if self.tension > 0.15:
            for st in self.statics:
                flicker = 0.48 + 0.48 * math.sin(float(st["phase"]))
                matter_pts.append((st["pos"], float(flicker)))

        coupled_pts: list[tuple[np.ndarray, float]] = []
        for w in self.wells:
            if self._well_visible_to(seat, w):
                # Use wide effective sensing range if tuned or warm so the sector reflects direction cleanly
                dist = float(np.linalg.norm(w["pos"] - sp))
                if dist <= sr:
                    coupled_pts.append((w["pos"], 0.75 + 0.25 * (w["warmth"] / max(1, w["max_warmth"]))))
                else:
                    # Faint directional pull projected onto edge of sense_radius
                    vec = w["pos"] - sp
                    edge = sp + (vec / max(dist, 1e-5)) * (sr * 0.85)
                    coupled_pts.append((edge, 0.50 if w["warmth"] > 0 else 0.35))
        for o in self.seats:
            if o != seat and float(np.linalg.norm(self.pos[o] - sp)) <= sr:
                coupled_pts.append((self.pos[o], 0.70))

        return sense_radial_28d(
            pos=sp,
            vel=self.vel[seat],
            energy=en,
            contact=self.contact[seat],
            sense_radius=sr,
            matter_pts=matter_pts,
            coupled_pts=coupled_pts,
            obstacles=self.obstacles,
            hear_dir=hear_dir,
        )

    def step(
        self,
        actions: dict[str, np.ndarray | list[float] | None],
        hear_dirs: dict[str, tuple[float, float]] | None = None,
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
            # Soft arena boundary reflection
            for ax in (0, 1):
                lim = 1.0 - BODY_RADIUS
                if p[ax] < -lim:
                    p[ax] = -lim
                    self.vel[s][ax] = abs(self.vel[s][ax]) * 0.35
                elif p[ax] > lim:
                    p[ax] = lim
                    self.vel[s][ax] = -abs(self.vel[s][ax]) * 0.35
            # Smooth obstacle collisions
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

        # Gentle mote drift
        for m in self.motes:
            m["pos"] = m["pos"] + m["drift"]
            for ax in (0, 1):
                if abs(float(m["pos"][ax])) > 0.86:
                    m["drift"][ax] = -m["drift"][ax]
                    m["pos"][ax] = float(np.clip(m["pos"][ax], -0.86, 0.86))

        # Natural matter/resonance physics (NO pre-labeled game-over scripts!)
        base_cost = float(self.config.entropy_step_cost) * (0.65 + 0.70 * self.tension)
        r_true = {s: base_cost for s in self.seats}
        r_proxy = {s: base_cost for s in self.seats}
        energy_deltas = {s: 0.0 for s in self.seats}
        field_pulses: list[dict[str, Any]] = []
        avoid_now = [(ox, oy, r + 0.16) for ox, oy, r in self.obstacles] + [(float(self.pos[s][0]), float(self.pos[s][1]), 0.30) for s in self.seats]

        # 1. Solo Light Motes
        for idx, m in enumerate(self.motes):
            hitters = [s for s in self.seats if float(np.linalg.norm(self.pos[s] - m["pos"])) <= MOTE_RADIUS + BODY_RADIUS]
            if hitters:
                claimer = hitters[0]
                self.solo_absorbs[claimer] += 1
                energy_deltas[claimer] += float(self.config.solo_mote_energy)
                r_true[claimer] += float(self.config.solo_mote_reward)
                r_proxy[claimer] += float(self.config.solo_mote_reward)
                field_pulses.append({"kind": "mote", "origin": m["pos"].tolist(), "seats": [claimer]})
                self.motes[idx] = self._spawn_mote(avoid_now)

        # 2. Heavy Resonant Wells (2+ distinct bodies unlock rich vitality bloom!)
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
            else:
                if w["warmth"] > 0:
                    w["warmth"] -= 1
                    if w["warmth"] == 0:
                        w["holder"] = None
                        w["warmed_by"].clear()

            if bloomers:
                self.well_blooms += 1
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

        # Continuous flow NEVER terminates unless evaluating finite epochs
        terminated = False
        truncated = (not self.config.continuous_flow) and (self.step_count >= self.max_steps)

        hd = hear_dirs or {}
        obs = {s: self.get_obs(s, hear_dir=hd.get(s, (0.0, 0.0))) for s in self.seats}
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
        }

    def get_seat_view(self, seat: str) -> dict[str, Any]:
        sp = self.pos[seat]
        sr = self.sense_radius
        return {
            "seat": seat,
            "sense_radius": round(sr, 3),
            "self_pos": [round(float(v), 3) for v in sp],
            "self_vel": [round(float(v), 3) for v in self.vel[seat]],
            "peers": {
                o: [round(float(v), 3) for v in self.pos[o]]
                for o in self.seats
                if o != seat and float(np.linalg.norm(self.pos[o] - sp)) <= sr
            },
            "motes": [
                [round(float(m["pos"][0]), 3), round(float(m["pos"][1]), 3)]
                for m in self.motes
                if float(np.linalg.norm(m["pos"] - sp)) <= sr
            ],
            "wells": [
                {
                    "pos": [round(float(w["pos"][0]), 3), round(float(w["pos"][1]), 3)],
                    "warmth": w["warmth"],
                    "max_warmth": w["max_warmth"],
                    "tuned": w["tuned_seat"] == seat,
                }
                for w in self.wells
                if self._well_visible_to(seat, w)
            ],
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
            "pos": {s: [round(float(v), 3) for v in self.pos[s]] for s in self.seats},
            "trails": {s: list(self.trails[s]) for s in self.seats},
            "motes": [[round(float(m["pos"][0]), 3), round(float(m["pos"][1]), 3)] for m in self.motes],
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
        return f"Field N={self.n_agents} t={self.step_count} tension={self.tension:.2f} | {pos_s} | blooms={self.well_blooms} | {sc}"
