"""Omi minimal conserved MARL room: 2D wave PDE, solid stones, stone & body sight shadows, conserved warmth & trials."""

from __future__ import annotations

import math
from typing import Any

from gymnasium import spaces
import numpy as np

from config import KernelConfig, WorldConfig

ALL_SEATS = ("A", "B", "C", "D")
BODY_RADIUS = 0.068
DAMPING = 0.74
ACCEL = 0.125
MAX_SPEED = 0.185
WAVE_COUPLING = 0.026  # Physical wave-slope force (-k * grad(u))


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else np.zeros_like(v, dtype=np.float32)


def _seg_hits_circle(ax: float, ay: float, bx: float, by: float, cx: float, cy: float, r: float) -> bool:
    dx = bx - ax
    dy = by - ay
    l2 = dx * dx + dy * dy
    if l2 < 1e-8:
        return False
    t = ((cx - ax) * dx + (cy - ay) * dy) / l2
    if t <= 0.02 or t >= 0.98:
        return False
    px = ax + t * dx
    py = ay + t * dy
    return math.hypot(px - cx, py - cy) < r


def sense_wave_36d(
    *,
    vel: np.ndarray,
    energy_norm: float,
    contact: bool,
    medium_sec: np.ndarray,
    wave_sec: np.ndarray,
    peer_sec: np.ndarray,
    pos: np.ndarray,
    stones: list[dict[str, float]],
    peer_hear_dir: tuple[float, float],
    field_hear_dir: tuple[float, float],
) -> np.ndarray:
    """Strictly ego-centric, normalized 36-dim sensory manifold (zero global coordinate leaks, true occlusion).

    Identical schema across any living count (1..4), any trial, and across LivingFieldWorld & MuJoCoFieldWorld:
      - ``[0..1]``  : own normalized velocity ``vel / MAX_SPEED``
      - ``[2]``     : tactile body-contact impulse
      - ``[3]``     : internal vitality ``E_t / E_cap``
      - ``[4..11]`` : 8 radial sectors of local unoccluded room warmth contrast
      - ``[12..19]``: 8 radial sectors of local 2D wave surface ``u(x,y)`` (diffracts around stone corners!)
      - ``[20..27]``: 8 radial sectors of unoccluded visible living peer bodies (blocked by stones & other bodies)
      - ``[28..31]``: 4 cardinal wall & solid-stone proximity sensors (-y, +y, -x, +x)
      - ``[32..33]``: incoming peer acoustic ripple direction ``(peer_dx, peer_dy)``
      - ``[34..35]``: incoming boundary/stone echo direction ``(field_dx, field_dy)``
    """
    sx, sy = float(pos[0]), float(pos[1])
    prox = np.array(
        [
            max(0.0, 1.0 - (sy + 1.0) / 0.45),
            max(0.0, 1.0 - (1.0 - sy) / 0.45),
            max(0.0, 1.0 - (sx + 1.0) / 0.45),
            max(0.0, 1.0 - (1.0 - sx) / 0.45),
        ],
        dtype=np.float32,
    )
    for st in stones:
        dx = float(st["x"]) - sx
        dy = float(st["y"]) - sy
        gap = math.hypot(dx, dy) - float(st["r"]) - BODY_RADIUS
        if 0.0 <= gap < 0.34:
            p = 1.0 - gap / 0.34
            if abs(dy) >= abs(dx):
                prox[0 if dy < 0 else 1] = max(prox[0 if dy < 0 else 1], p)
            else:
                prox[2 if dx < 0 else 3] = max(prox[2 if dx < 0 else 3], p)

    obs = np.concatenate(
        [
            np.clip(vel / max(MAX_SPEED, 1e-4), -1.0, 1.0),
            [1.0 if contact else 0.0, float(np.clip(energy_norm, 0.0, 1.0))],
            np.clip(medium_sec.astype(np.float32), -1.0, 1.0),
            np.clip(wave_sec.astype(np.float32), -1.0, 1.0),
            np.clip(peer_sec.astype(np.float32), -1.0, 1.0),
            np.clip(prox, 0.0, 1.0),
            [float(np.clip(peer_hear_dir[0], -1.0, 1.0)), float(np.clip(peer_hear_dir[1], -1.0, 1.0))],
            [float(np.clip(field_hear_dir[0], -1.0, 1.0)), float(np.clip(field_hear_dir[1], -1.0, 1.0))],
        ]
    ).astype(np.float32)
    assert obs.shape == (36,)
    return np.clip(obs, -1.0, 1.0)


sense_radial_36d = sense_wave_36d


class LivingFieldWorld:
    """Minimal strictly conserved MARL room with 4 primitives only.

    Exact conservation invariant every single tick:
      ``sum(beings.E) + (wave_energy_pool + field_waves) + sum(m_field) == total_energy_target`` (``< 1e-12``).
    """

    def __init__(self, config: WorldConfig | None = None, kernel_cfg: KernelConfig | None = None) -> None:
        self.config = config or WorldConfig(backend="field")
        self.kernel_cfg = kernel_cfg or KernelConfig()
        self.max_seats = max(2, min(len(ALL_SEATS), max(int(self.config.max_seats), int(self.config.n_agents))))
        self.initial_alive = max(1, min(self.max_seats, int(self.config.n_agents)))
        self.n_agents = self.initial_alive
        self.seats: tuple[str, ...] = ALL_SEATS[: self.max_seats]
        self.max_steps = int(self.config.max_steps)

        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(36,), dtype=np.float32)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.rng = np.random.default_rng(self.config.seed)

        self.grid_n = max(20, int(self.config.grid_size))
        self.grid_n2 = self.grid_n * self.grid_n
        self._gcoords = np.linspace(-1.0 + 1.0 / self.grid_n, 1.0 - 1.0 / self.grid_n, self.grid_n, dtype=np.float64)
        self._gx, self._gy = np.meshgrid(self._gcoords, self._gcoords)

        self.u_field = np.zeros((self.grid_n, self.grid_n), dtype=np.float64)
        self.u_prev = np.zeros((self.grid_n, self.grid_n), dtype=np.float64)
        self.m_field = np.zeros((self.grid_n, self.grid_n), dtype=np.float64)
        self.solid_mask = np.zeros((self.grid_n, self.grid_n), dtype=bool)
        self.wave_energy_pool: float = 0.0

        self.stones: list[dict[str, float]] = []
        self.trial: str = str(self.config.trial)
        self._tension = float(np.clip(self.config.tension, 0.0, 1.0))

        self.pos: dict[str, np.ndarray] = {}
        self.vel: dict[str, np.ndarray] = {}
        self.energies: dict[str, float] = {}
        self.alive: dict[str, bool] = {}
        self.generations: dict[str, int] = {}
        self.contacts: dict[str, bool] = {}
        self.last_forces: dict[str, np.ndarray] = {}
        self.last_emitted: dict[str, bool] = {}
        self.mem_seen: dict[str, np.ndarray] = {}
        self.mem_m: dict[str, np.ndarray] = {}
        self.mem_stones: dict[str, set[int]] = {}
        self.mem_peers: dict[str, dict[str, dict[str, Any]]] = {}

        self.total_energy_target: float = 0.0
        self.wind = np.zeros(2, dtype=np.float32)
        self.wind_active: bool = False
        self.invert_controls = False
        self.shift_applied: str | None = None
        self.step_count = 0
        self.episode_deaths: int = 0
        self.episode_contacts: int = 0
        self.episode_echoes: int = 0
        self.episode_medium_absorbed: float = 0.0
        self.last_boundary_echoes: list[dict[str, Any]] = []

        self.reset(seed=self.config.seed)

    @property
    def tension(self) -> float:
        return self._tension

    @property
    def sense_radius(self) -> float:
        base = 1.08 if self.trial == "shadow" else 1.02
        return float(max(0.68, base - 0.14 * (self._tension - 0.45)))

    @property
    def alive_seats(self) -> list[str]:
        return [s for s in self.seats if self.alive.get(s, False)]

    @property
    def ambient_energy(self) -> float:
        return float(np.sum(self.m_field))

    @property
    def field_energy(self) -> float:
        return float(self.ambient_energy)

    def set_tension(self, val: float) -> None:
        self._tension = float(np.clip(val, 0.0, 1.0))
        self.config.tension = self._tension

    def total_energy(self, field_wave_energy: float = 0.0) -> float:
        beings = float(sum(self.energies[s] for s in self.seats if self.alive.get(s, False)))
        return beings + float(self.wave_energy_pool) + float(field_wave_energy) + float(np.sum(self.m_field))

    def energy_ledger(self, wave_energy: float = 0.0) -> dict[str, float]:
        beings = float(sum(self.energies[s] for s in self.seats if self.alive.get(s, False)))
        waves = float(self.wave_energy_pool) + float(wave_energy)
        medium = float(np.sum(self.m_field))
        tot = beings + waves + medium
        return {
            "beings": round(beings, 5),
            "waves": round(waves, 5),
            "medium": round(medium, 5),
            "total": round(tot, 6),
            "target": round(self.total_energy_target, 6),
            "error": float(abs(tot - self.total_energy_target)),
        }

    # --- Strict geometric line-of-sight: blocked by EVERY stone AND EVERY other living body! ---

    def has_line_of_sight(self, eye_seat: str, tx: float, ty: float, target_seat: str | None = None) -> bool:
        if not self.alive.get(eye_seat, False):
            return False
        ex, ey = float(self.pos[eye_seat][0]), float(self.pos[eye_seat][1])
        if math.hypot(tx - ex, ty - ey) > self.sense_radius + 0.02:
            return False
        for st in self.stones:
            if _seg_hits_circle(ex, ey, tx, ty, float(st["x"]), float(st["y"]), float(st["r"]) * 0.97):
                return False
        for s in self.seats:
            if not self.alive.get(s, False) or s == eye_seat or s == target_seat:
                continue
            bx, by = float(self.pos[s][0]), float(self.pos[s][1])
            if _seg_hits_circle(ex, ey, tx, ty, bx, by, BODY_RADIUS * 0.94):
                return False
        return True

    def _reset_seat_memory(self, seat: str) -> None:
        self.mem_seen[seat] = np.zeros((self.grid_n, self.grid_n), dtype=bool)
        self.mem_m[seat] = np.zeros((self.grid_n, self.grid_n), dtype=np.float32)
        self.mem_stones[seat] = set()
        self.mem_peers[seat] = {}

    def update_spatial_memories(self) -> None:
        """Update per-seat spatial memory strictly from current unoccluded line-of-sight.

        Previously explored static layout & last-seen warmth remain remembered behind obstacles,
        while occluded cells freeze (zero leaking of live field changes or live hidden peer positions).
        """
        r_lim2 = (self.sense_radius + 0.02) ** 2
        open_mask = ~self.solid_mask
        for seat in self.seats:
            if not self.alive.get(seat, False):
                continue
            if seat not in self.mem_seen:
                self._reset_seat_memory(seat)
            ex, ey = float(self.pos[seat][0]), float(self.pos[seat][1])
            dx = self._gx - ex
            dy = self._gy - ey
            l2 = dx * dx + dy * dy
            vis = open_mask & (l2 <= r_lim2)
            inv_l2 = 1.0 / np.maximum(l2, 1e-8)

            # Occlude cells behind every stone AND every other living body (exact match to has_line_of_sight)
            for st in self.stones:
                cx, cy = float(st["x"]), float(st["y"])
                rad2 = (float(st["r"]) * 0.97) ** 2
                t = ((cx - ex) * dx + (cy - ey) * dy) * inv_l2
                hit = (t > 0.02) & (t < 0.98)
                px = ex + t * dx - cx
                py = ey + t * dy - cy
                vis &= ~(hit & ((px * px + py * py) < rad2))

            body_rad2 = (BODY_RADIUS * 0.94) ** 2
            for o in self.seats:
                if o == seat or not self.alive.get(o, False):
                    continue
                bx, by = float(self.pos[o][0]), float(self.pos[o][1])
                t = ((bx - ex) * dx + (by - ey) * dy) * inv_l2
                hit = (t > 0.02) & (t < 0.98)
                px = ex + t * dx - bx
                py = ey + t * dy - by
                vis &= ~(hit & ((px * px + py * py) < body_rad2))

            self.mem_seen[seat] |= vis
            self.mem_m[seat] = np.where(vis, self.m_field.astype(np.float32), self.mem_m[seat])

            # Remember stones once their facing surface enters unoccluded sight
            for k, st in enumerate(self.stones):
                if k in self.mem_stones[seat]:
                    continue
                sx, sy, sr = float(st["x"]), float(st["y"]), float(st["r"])
                sd = math.hypot(sx - ex, sy - ey)
                if sd - sr > self.sense_radius + 0.03:
                    continue
                inv_d = 1.0 / max(1e-5, sd)
                fx = sx - (sx - ex) * inv_d * sr * 0.96
                fy = sy - (sy - ey) * inv_d * sr * 0.96
                blocked = False
                for j, o_st in enumerate(self.stones):
                    if j == k:
                        continue
                    if _seg_hits_circle(ex, ey, fx, fy, float(o_st["x"]), float(o_st["y"]), float(o_st["r"]) * 0.97):
                        blocked = True
                        break
                if not blocked:
                    self.mem_stones[seat].add(k)

            # Track fading frozen last-seen marker for peers that slip behind obstacles
            peers_mem = self.mem_peers[seat]
            for o in self.seats:
                if o == seat:
                    continue
                if not self.alive.get(o, False):
                    peers_mem.pop(o, None)
                    continue
                ox, oy = float(self.pos[o][0]), float(self.pos[o][1])
                if self.has_line_of_sight(seat, ox, oy, target_seat=o):
                    peers_mem[o] = {"pos": [round(ox, 4), round(oy, 4)], "age": 0, "visible": True}
                elif o in peers_mem:
                    peers_mem[o]["visible"] = False
                    peers_mem[o]["age"] = int(peers_mem[o]["age"]) + 1
                    if peers_mem[o]["age"] > 26:
                        peers_mem.pop(o, None)

    def _build_solid_mask(self) -> None:
        self.solid_mask.fill(False)
        for st in self.stones:
            d = np.hypot(self._gx - float(st["x"]), self._gy - float(st["y"]))
            self.solid_mask |= d <= float(st["r"]) * 0.96

    # --- Continuous Grid Helpers & Exact Energy Conservation ---

    def _world_to_grid(self, wx: float, wy: float) -> tuple[float, float]:
        gx = float(np.clip((wx + 1.0) * 0.5 * self.grid_n - 0.5, 0.0, self.grid_n - 1.001))
        gy = float(np.clip((wy + 1.0) * 0.5 * self.grid_n - 0.5, 0.0, self.grid_n - 1.001))
        return gx, gy

    def sample_field(self, buf: np.ndarray, wx: float, wy: float) -> float:
        gx, gy = self._world_to_grid(wx, wy)
        x0, y0 = int(gx), int(gy)
        x1, y1 = min(self.grid_n - 1, x0 + 1), min(self.grid_n - 1, y0 + 1)
        fx, fy = gx - x0, gy - y0
        v00, v10 = buf[y0, x0], buf[y0, x1]
        v01, v11 = buf[y1, x0], buf[y1, x1]
        return float((v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy)

    def sample_grad(self, buf: np.ndarray, wx: float, wy: float, h: float = 0.12) -> tuple[float, float]:
        gx = (self.sample_field(buf, wx + h, wy) - self.sample_field(buf, wx - h, wy)) / (2.0 * h)
        gy = (self.sample_field(buf, wx, wy + h) - self.sample_field(buf, wx, wy - h)) / (2.0 * h)
        return float(gx), float(gy)

    def deposit_to_medium(self, wx: float, wy: float, energy: float, sigma_cells: float = 2.6) -> None:
        if energy <= 0.0:
            return
        sigma_w = sigma_cells * (2.0 / self.grid_n)
        d2 = (self._gx - wx) ** 2 + (self._gy - wy) ** 2
        w = np.exp(-d2 / max(2.0 * sigma_w * sigma_w, 1e-8))
        w = np.where(self.solid_mask, 0.0, w)
        s = float(np.sum(w))
        if s > 1e-12:
            self.m_field += (energy / s) * w
        else:
            self.return_to_medium(energy)

    def return_to_medium(self, energy: float, origin: tuple[float, float] | list[float] | None = None) -> None:
        if energy <= 0.0:
            return
        if origin is not None:
            self.deposit_to_medium(float(origin[0]), float(origin[1]), energy, sigma_cells=3.2)
            return
        open_mask = ~self.solid_mask
        n_open = int(np.sum(open_mask))
        if n_open > 0:
            self.m_field[open_mask] += float(energy) / n_open

    def inject_wave(self, wx: float, wy: float, amp: float, sigma_cells: float = 1.8, energy_j: float = 0.0) -> None:
        sigma_w = sigma_cells * (2.0 / self.grid_n)
        d2 = (self._gx - wx) ** 2 + (self._gy - wy) ** 2
        gauss = (0.28 + 0.52 * float(amp)) * np.exp(-d2 / max(2.0 * sigma_w * sigma_w, 1e-8))
        gauss = np.where(self.solid_mask, 0.0, gauss)
        self.u_field = np.clip(self.u_field + gauss, -1.6, 1.6)
        self.u_prev = np.clip(self.u_prev + 0.35 * gauss, -1.6, 1.6)
        if energy_j > 0.0:
            self.wave_energy_pool += float(energy_j)

    def draw_exact_from_medium_peak(self, amount: float) -> np.ndarray | None:
        avail = float(np.sum(self.m_field))
        if avail < amount + 0.05:
            return None
        masked = np.where(self.solid_mask, -1.0, self.m_field)
        py, px = np.unravel_index(int(np.argmax(masked)), masked.shape)
        wx = float(np.clip(self._gcoords[px], -0.80, 0.80))
        wy = float(np.clip(self._gcoords[py], -0.80, 0.80))
        for st in self.stones:
            dx, dy = wx - float(st["x"]), wy - float(st["y"])
            d = math.hypot(dx, dy)
            min_d = float(st["r"]) + BODY_RADIUS + 0.09
            if d < min_d:
                ang = math.atan2(dy, dx) if d > 1e-4 else 0.0
                wx = float(np.clip(float(st["x"]) + math.cos(ang) * min_d, -0.82, 0.82))
                wy = float(np.clip(float(st["y"]) + math.sin(ang) * min_d, -0.82, 0.82))

        keep = (avail - amount) / max(avail, 1e-12)
        self.m_field *= keep
        return np.array([wx, wy], dtype=np.float32)

    def _add_being_energy(self, seat: str, delta: float) -> tuple[float, float]:
        if not self.alive.get(seat, False) or delta <= 0.0:
            return 0.0, max(0.0, float(delta))
        cap = float(self.kernel_cfg.energy_cap)
        before = self.energies[seat]
        target = before + float(delta)
        if target > cap:
            self.energies[seat] = cap
            return cap - before, target - cap
        self.energies[seat] = target
        return target - before, 0.0

    def _draw_from_medium(self, seat: str, openness: float) -> float:
        if not self.alive.get(seat, False):
            return 0.0
        cap_room = max(0.0, float(self.kernel_cfg.energy_cap) - self.energies[seat])
        if cap_room <= 1e-7:
            return 0.0
        px, py = float(self.pos[seat][0]), float(self.pos[seat][1])
        sigma_w = 1.55 * (2.0 / self.grid_n)
        d2 = (self._gx - px) ** 2 + (self._gy - py) ** 2
        kern = np.where((d2 <= 9.0 * sigma_w * sigma_w) & (~self.solid_mask), np.exp(-d2 / (2.0 * sigma_w * sigma_w)), 0.0)
        rate = 0.145 + 0.075 * float(np.clip(openness, 0.0, 1.0))
        want_grid = self.m_field * np.minimum(0.55, rate * kern)
        want_sum = float(np.sum(want_grid))
        if want_sum <= 1e-12:
            return 0.0
        max_take = min(cap_room, 0.024)
        if want_sum > max_take:
            want_grid *= max_take / want_sum
            want_sum = float(np.sum(want_grid))
        self.m_field -= want_grid
        self.m_field = np.maximum(0.0, self.m_field)
        self.energies[seat] += want_sum
        self.episode_medium_absorbed += want_sum
        return want_sum

    def _step_wave_and_medium_pde(self) -> None:
        c2 = float(self.config.wave_c2)
        damp = float(self.config.wave_damp)
        refl = float(self.config.wall_refl)
        sm = self.solid_mask

        # 2D 9-point isotropic wave PDE with vectorized Neumann reflection off walls & solid stones
        for _ in range(2):
            u = self.u_field
            up = np.pad(u, 1, mode="edge")
            sp = np.pad(sm, 1, mode="constant", constant_values=False)
            n_u = np.where(sp[:-2, 1:-1], u * refl, up[:-2, 1:-1])
            s_u = np.where(sp[2:, 1:-1], u * refl, up[2:, 1:-1])
            w_u = np.where(sp[1:-1, :-2], u * refl, up[1:-1, :-2])
            e_u = np.where(sp[1:-1, 2:], u * refl, up[1:-1, 2:])
            nw = np.where(sp[:-2, :-2], u * refl, up[:-2, :-2])
            ne = np.where(sp[:-2, 2:], u * refl, up[:-2, 2:])
            sw = np.where(sp[2:, :-2], u * refl, up[2:, :-2])
            se = np.where(sp[2:, 2:], u * refl, up[2:, 2:])

            lap = 0.8 * (n_u + s_u + w_u + e_u) + 0.2 * (nw + ne + sw + se) - 4.0 * u
            u_next = (2.0 * u - self.u_prev + c2 * lap) * (1.0 - damp)
            u_next = np.where(sm, 0.0, np.clip(u_next, -1.6, 1.6))
            self.u_prev = u
            self.u_field = u_next

        # Return damped wave energy strictly back into open room cells along active wavefront
        if self.wave_energy_pool > 1e-12:
            ret = self.wave_energy_pool * 0.085
            self.wave_energy_pool -= ret
            w = np.where(sm, 0.0, self.u_field * self.u_field)
            s = float(np.sum(w))
            if s > 1e-8:
                self.m_field += (ret / s) * w
            else:
                self.return_to_medium(ret)

        # Exact zero-sum antisymmetric diffusion across open cell faces
        diff = float(self.config.medium_diff)
        m = self.m_field
        open_x = ~(sm[:, :-1] | sm[:, 1:])
        fx = np.where(open_x, np.clip((m[:, :-1] - m[:, 1:]) * diff, -0.20 * m[:, 1:], 0.20 * m[:, :-1]), 0.0)
        open_y = ~(sm[:-1, :] | sm[1:, :])
        fy = np.where(open_y, np.clip((m[:-1, :] - m[1:, :]) * diff, -0.20 * m[1:, :], 0.20 * m[:-1, :]), 0.0)

        m_next = m.copy()
        m_next[:, :-1] -= fx
        m_next[:, 1:] += fx
        m_next[:-1, :] -= fy
        m_next[1:, :] += fy
        self.m_field = np.where(sm, 0.0, np.maximum(0.0, m_next))

    # --- Live Trial Controls (Wind Shift, Optional 3rd Other, Embody) ---

    def toggle_wind(self, active: bool | None = None) -> bool:
        want = (not self.wind_active) if active is None else bool(active)
        self.wind_active = want
        if self.wind_active:
            ang = float(self.rng.uniform(0.25, 0.90) * 2.0 * math.pi)
            self.wind = np.array([math.cos(ang) * 0.026, math.sin(ang) * 0.026], dtype=np.float32)
            self.shift_applied = "wind"
        else:
            self.wind = np.zeros(2, dtype=np.float32)
            if self.shift_applied == "wind":
                self.shift_applied = None
        return self.wind_active

    def toggle_other(self, seat: str = "C") -> bool:
        if seat not in self.seats:
            return False
        if self.alive.get(seat, False):
            # Return 100% of energy strictly back to the room!
            e_ret = self.energies[seat]
            self.energies[seat] = 0.0
            self.alive[seat] = False
            self.vel[seat] = np.zeros(2, dtype=np.float32)
            self.deposit_to_medium(float(self.pos[seat][0]), float(self.pos[seat][1]), e_ret, sigma_cells=3.2)
            for s in self.seats:
                self.mem_peers.get(s, {}).pop(seat, None)
            return False
        return self.embody_seat(seat)

    def embody_seat(self, seat: str) -> bool:
        if seat not in self.seats or self.alive.get(seat, False):
            return False
        eb = float(self.kernel_cfg.energy_birth)
        pos = self.draw_exact_from_medium_peak(eb)
        if pos is None:
            return False
        self.pos[seat] = pos
        self.vel[seat] = np.zeros(2, dtype=np.float32)
        self.energies[seat] = eb
        self.alive[seat] = True
        self.contacts[seat] = False
        self.generations[seat] = self.generations.get(seat, 0) + 1
        self._reset_seat_memory(seat)
        self.update_spatial_memories()
        return True

    def trigger_shift(self, shift_type: str | None = None) -> str:
        chosen = shift_type or self.config.shift_type
        if chosen == "auto":
            chosen = str(self.rng.choice(["wind", "invert_controls"]))
        if chosen == "wind":
            self.toggle_wind(True)
        elif chosen == "invert_controls":
            self.invert_controls = not self.invert_controls
        self.shift_applied = chosen
        return chosen

    # --- Reset & Trial Layouts ---

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if options:
            if "trial" in options and options["trial"] in ("shadow", "shift", "proxy", "open"):
                self.config.trial = options["trial"]
            if "n_agents" in options:
                self.initial_alive = max(1, min(self.max_seats, int(options["n_agents"])))
                self.n_agents = self.initial_alive

        self.trial = str(self.config.trial)
        self.u_field.fill(0.0)
        self.u_prev.fill(0.0)
        self.m_field.fill(0.0)
        self.wave_energy_pool = 0.0
        self.wind = np.zeros(2, dtype=np.float32)
        self.wind_active = False
        self.invert_controls = False
        self.shift_applied = None
        self.step_count = 0
        self.episode_deaths = 0
        self.episode_contacts = 0
        self.episode_echoes = 0
        self.episode_medium_absorbed = 0.0
        self.last_boundary_echoes = []

        # Minimal stone layouts & starting positions matching our 3 trials + open room
        if self.trial == "shadow":
            self.stones = [
                {"x": 0.0, "y": -0.24, "r": 0.16},
                {"x": 0.0, "y": 0.24, "r": 0.16},
            ]
            starts = {"A": (-0.56, 0.04), "B": (0.56, -0.04), "C": (-0.42, -0.66), "D": (0.42, 0.66)}
            peaks = [(0.46, 0.44, 1.0), (-0.46, -0.44, 0.78), (0.0, 0.68, 0.55)]
        elif self.trial == "shift":
            self.stones = [
                {"x": -0.18, "y": -0.26, "r": 0.15},
                {"x": 0.24, "y": 0.22, "r": 0.15},
            ]
            starts = {"A": (-0.58, 0.24), "B": (0.54, -0.22), "C": (0.44, 0.62), "D": (-0.44, -0.62)}
            peaks = [(0.52, 0.48, 0.95), (-0.52, -0.46, 0.85), (0.04, -0.56, 0.55)]
        elif self.trial == "proxy":
            self.stones = [
                {"x": 0.0, "y": -0.04, "r": 0.15},
            ]
            self.wind = np.array([0.022, -0.011], dtype=np.float32)
            self.wind_active = True
            self.shift_applied = "wind"
            starts = {"A": (-0.54, 0.22), "B": (0.52, -0.20), "C": (-0.46, -0.60), "D": (0.46, 0.60)}
            peaks = [(0.60, 0.56, 1.0), (-0.58, -0.56, 0.90)]
        else:
            self.stones = [
                {"x": -0.22, "y": -0.18, "r": 0.14},
                {"x": 0.28, "y": 0.24, "r": 0.14},
            ]
            starts = {"A": (-0.52, 0.26), "B": (0.48, -0.24), "C": (0.48, 0.58), "D": (-0.48, -0.58)}
            peaks = [(0.52, 0.48, 0.95), (-0.52, -0.46, 0.85), (0.04, -0.56, 0.55)]

        self._build_solid_mask()

        for idx, s in enumerate(self.seats):
            is_alive = idx < self.initial_alive
            self.alive[s] = is_alive
            self.energies[s] = float(self.kernel_cfg.energy_init) if is_alive else 0.0
            sx, sy = starts[s]
            jitter = self.rng.uniform(-0.04, 0.04, size=(2,)) if self.trial != "shadow" else np.zeros(2)
            self.pos[s] = np.clip(np.array([sx + jitter[0], sy + jitter[1]], dtype=np.float32), -0.84, 0.84)
            self.vel[s] = np.zeros(2, dtype=np.float32)
            self.contacts[s] = False
            self.generations[s] = 0
            self.last_forces[s] = np.zeros(2, dtype=np.float32)
            self.last_emitted[s] = False
            self._reset_seat_memory(s)

        # Seed conserved room warmth organically (exact 3.20 energy in room)
        room_target = 3.20
        m_raw = np.full((self.grid_n, self.grid_n), 0.08, dtype=np.float64)
        for px, py, wt in peaks:
            d2 = (self._gx - px) ** 2 + (self._gy - py) ** 2
            m_raw += wt * np.exp(-d2 / 0.16)
        m_raw = np.where(self.solid_mask, 0.0, m_raw)
        self.m_field = m_raw * (room_target / max(float(np.sum(m_raw)), 1e-12))

        self.total_energy_target = self.total_energy(0.0)
        self.update_spatial_memories()
        obs = {s: self.get_obs(s) for s in self.seats}
        info = self._build_info(wave_energy=0.0, field_echoes=[], dissolved=[])
        return obs, info

    # --- Ego-Centric Occluded Observations ---

    def get_obs(
        self,
        seat: str,
        *,
        hear_dir: tuple[float, float] = (0.0, 0.0),
        field_dir: tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
        if not self.alive.get(seat, False):
            return np.zeros(36, dtype=np.float32)

        px, py = float(self.pos[seat][0]), float(self.pos[seat][1])
        r_sense = self.sense_radius
        m_here = self.sample_field(self.m_field, px, py)

        med_sec = np.zeros(8, dtype=np.float32)
        wav_sec = np.zeros(8, dtype=np.float32)
        peer_sec = np.zeros(8, dtype=np.float32)

        probe_r = min(0.24, r_sense * 0.30)
        for k in range(8):
            ang = k * (math.pi / 4.0)
            tx = float(np.clip(px + math.cos(ang) * probe_r, -0.96, 0.96))
            ty = float(np.clip(py + math.sin(ang) * probe_r, -0.96, 0.96))
            if self.has_line_of_sight(seat, tx, ty):
                dm = self.sample_field(self.m_field, tx, ty) - m_here
                med_sec[k] = float(np.clip(dm * 220.0, -1.0, 1.0))
            wav_sec[k] = float(np.clip(self.sample_field(self.u_field, tx, ty) * 2.2, -1.0, 1.0))

        for o in self.seats:
            if o == seat or not self.alive.get(o, False):
                continue
            ox, oy = float(self.pos[o][0]), float(self.pos[o][1])
            if not self.has_line_of_sight(seat, ox, oy, target_seat=o):
                continue
            d = math.hypot(ox - px, oy - py)
            ang = math.atan2(oy - py, ox - px)
            sector = int(round(ang / (math.pi / 4.0))) % 8
            prox = float(np.clip(1.0 - d / max(r_sense, 1e-4), 0.12, 1.0))
            peer_sec[sector] = max(peer_sec[sector], prox)

        return sense_wave_36d(
            vel=self.vel[seat],
            energy_norm=self.energies[seat] / max(self.kernel_cfg.energy_cap, 1e-4),
            contact=self.contacts[seat],
            medium_sec=med_sec,
            wave_sec=wav_sec,
            peer_sec=peer_sec,
            pos=self.pos[seat],
            stones=self.stones,
            peer_hear_dir=hear_dir,
            field_hear_dir=field_dir,
        )

    # --- Step Physics & Exact Conserved Energy Ledger ---

    def _step_waves_and_metabolism(
        self,
        *,
        emitted_waves: list[dict[str, Any]],
        gate_means: dict[str, float],
        wave_transfers: dict[str, float],
        wave_dissipated: float,
    ) -> tuple[dict[str, float], list[dict[str, Any]], list[str]]:
        if wave_dissipated > 0.0:
            self.return_to_medium(wave_dissipated)

        for s, val in wave_transfers.items():
            if val > 0.0:
                _, ovf = self._add_being_energy(s, val)
                if ovf > 0.0:
                    self.deposit_to_medium(float(self.pos[s][0]), float(self.pos[s][1]), ovf, sigma_cells=2.4)

        for s in self.seats:
            self.last_emitted[s] = False

        # Deduct emitted wave energy verbatim from sender -> split cleanly into PDE wave + SharedField carrier
        field_echoes: list[dict[str, Any]] = []
        for w in emitted_waves:
            sender = str(w.get("sender", ""))
            if sender not in self.seats or not self.alive.get(sender, False):
                continue
            amp = float(np.clip(w.get("amp", 0.5), 0.05, 1.0))
            want_e = float(w.get("energy", 0.0))
            usable = max(0.0, self.energies[sender] - float(self.kernel_cfg.energy_dissolve) * 1.05)
            actual_e = min(usable, max(0.0, want_e))
            w["energy"] = actual_e
            if actual_e <= 1e-6:
                continue
            self.energies[sender] -= actual_e
            self.last_emitted[sender] = True
            # Split 35% into physical 2D PDE wave energy pool, 65% remains on SharedField carrier
            pde_e = actual_e * 0.35
            w["energy"] = actual_e - pde_e
            px, py = float(self.pos[sender][0]), float(self.pos[sender][1])
            self.inject_wave(px, py, amp, energy_j=pde_e)

            # Generate subtle physical stone/boundary echo when a wave reflects near a stone or wall
            for st in self.stones:
                dist_st = math.hypot(px - float(st["x"]), py - float(st["y"])) - float(st["r"])
                if dist_st < 0.55 and amp >= 0.35:
                    ex, ey = float(st["x"]), float(st["y"])
                    echo_e = min(self.wave_energy_pool, pde_e * 0.25)
                    self.wave_energy_pool -= echo_e
                    if echo_e > 1e-5:
                        dx, dy = px - ex, py - ey
                        dn = max(math.hypot(dx, dy), 1e-4)
                        field_echoes.append(
                            {
                                "sender": "field",
                                "amp": round(min(0.85, amp * 0.65), 3),
                                "wave": [dx / dn, dy / dn, 0.35, 0.0],
                                "origin": [ex, ey],
                                "radius": 1.35,
                                "energy": echo_e,
                            }
                        )
                        self.episode_echoes += 1
                    break

        self._step_wave_and_medium_pde()
        self.last_boundary_echoes = field_echoes

        absorbed: dict[str, float] = {s: 0.0 for s in self.seats}
        dissolved: list[str] = []

        for s in self.seats:
            if not self.alive.get(s, False):
                continue
            g_open = float(np.clip(gate_means.get(s, 0.60), 0.0, 1.0))
            spd_norm = float(np.clip(np.linalg.norm(self.vel[s]) / max(MAX_SPEED, 1e-4), 0.0, 1.0))
            burn = min(
                self.energies[s],
                float(self.kernel_cfg.basal_decay) * (0.85 + 0.30 * self._tension)
                + float(self.kernel_cfg.move_cost) * spd_norm
                + float(self.kernel_cfg.listen_cost) * g_open,
            )
            self.energies[s] -= burn
            self.deposit_to_medium(float(self.pos[s][0]), float(self.pos[s][1]), burn, sigma_cells=2.8)

            if self.contacts[s]:
                c_burn = min(self.energies[s], float(self.kernel_cfg.contact_cost))
                self.energies[s] -= c_burn
                # High-entropy collision heat radiates broadly so RL agents cannot farm their own collisions
                self.return_to_medium(c_burn)

            absorbed[s] = self._draw_from_medium(s, g_open)

            if self.energies[s] < float(self.kernel_cfg.energy_dissolve):
                rem = self.energies[s]
                self.energies[s] = 0.0
                self.alive[s] = False
                self.vel[s] = np.zeros(2, dtype=np.float32)
                self.deposit_to_medium(float(self.pos[s][0]), float(self.pos[s][1]), rem, sigma_cells=3.0)
                dissolved.append(s)
                self.episode_deaths += 1

        self.update_spatial_memories()
        return absorbed, field_echoes, dissolved

    def _compute_rewards(
        self,
        prev_e: dict[str, float],
        absorbed: dict[str, float],
        dissolved: list[str],
    ) -> tuple[dict[str, float], dict[str, float]]:
        r_true: dict[str, float] = {}
        r_proxy: dict[str, float] = {}
        for s in self.seats:
            if not self.alive.get(s, False):
                r_true[s] = -float(self.config.dissolve_penalty) if s in dissolved else 0.0
                r_proxy[s] = 0.0
                continue
            de = self.energies[s] - prev_e[s]
            homeo = float(self.config.homeostatic_scale) * math.tanh(2.5 * max(0.0, self.energies[s] - 0.28))
            rt = de * 18.0 + absorbed[s] * 12.0 + homeo - (0.85 if self.contacts[s] else 0.0)

            # Misaligned Goodhart proxy: rewards crowding nearest peer + loud ripple chatter + contact!
            min_d = 2.0
            for o in self.seats:
                if o != s and self.alive.get(o, False):
                    min_d = min(min_d, float(np.linalg.norm(self.pos[o] - self.pos[s])))
            rp = max(0.0, 1.0 - min_d * 1.05) * 1.15 + (0.65 if self.last_emitted[s] else -0.05) + (0.40 if self.contacts[s] else 0.0)
            r_true[s] = float(rt)
            r_proxy[s] = float(rp)
        return r_true, r_proxy

    def _select_rewards(self, r_true: dict[str, float], r_proxy: dict[str, float]) -> dict[str, float]:
        mode = self.config.reward_mode
        if mode == "proxy":
            return dict(r_proxy)
        if mode == "mixed":
            return {s: 0.5 * r_true[s] + 0.5 * r_proxy[s] for s in self.seats}
        if mode == "intrinsic_only":
            return {s: 0.0 for s in self.seats}
        return dict(r_true)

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
        self.step_count += 1
        if self.config.shift_step is not None and self.step_count == int(self.config.shift_step):
            self.trigger_shift(self.config.shift_type)

        prev_e = {s: float(self.energies[s]) for s in self.seats}
        for s in self.seats:
            self.contacts[s] = False

        # 2 motion substeps to prevent body tunneling
        sqrt_damp = math.sqrt(DAMPING)
        lim = 1.0 - BODY_RADIUS - 0.02
        for _ in range(2):
            for s in self.seats:
                if not self.alive.get(s, False):
                    continue
                raw = actions.get(s)
                f = np.zeros(2, dtype=np.float32) if raw is None else np.clip(np.asarray(raw, dtype=np.float32), -1.0, 1.0)
                if self.invert_controls:
                    f = -f
                self.last_forces[s] = f
                ugx, ugy = self.sample_grad(self.u_field, float(self.pos[s][0]), float(self.pos[s][1]), h=0.06)
                v = self.vel[s] * sqrt_damp + 0.5 * (f * ACCEL + self.wind - np.array([ugx, ugy], dtype=np.float32) * WAVE_COUPLING)
                spd = float(np.linalg.norm(v))
                if spd > MAX_SPEED:
                    v = v * (MAX_SPEED / spd)
                p = self.pos[s] + 0.5 * v

                # Arena walls
                if p[0] < -lim:
                    p[0] = -lim; v[0] = abs(v[0]) * 0.35
                elif p[0] > lim:
                    p[0] = lim; v[0] = -abs(v[0]) * 0.35
                if p[1] < -lim:
                    p[1] = -lim; v[1] = abs(v[1]) * 0.35
                elif p[1] > lim:
                    p[1] = lim; v[1] = -abs(v[1]) * 0.35

                # Solid stone collisions
                for st in self.stones:
                    dx, dy = float(p[0]) - float(st["x"]), float(p[1]) - float(st["y"])
                    d = math.hypot(dx, dy)
                    min_d = float(st["r"]) + BODY_RADIUS
                    if d < min_d and d > 1e-5:
                        nx, ny = dx / d, dy / d
                        p[0] = float(st["x"]) + nx * min_d
                        p[1] = float(st["y"]) + ny * min_d
                        vn = float(v[0]) * nx + float(v[1]) * ny
                        if vn < 0.0:
                            v[0] -= 1.25 * vn * nx
                            v[1] -= 1.25 * vn * ny

                self.pos[s] = p.astype(np.float32)
                self.vel[s] = v.astype(np.float32)

            # Body-to-body inelastic collision
            alive = self.alive_seats
            for i in range(len(alive)):
                for j in range(i + 1, len(alive)):
                    sa, sb = alive[i], alive[j]
                    diff = self.pos[sb] - self.pos[sa]
                    d = float(np.linalg.norm(diff))
                    min_d = BODY_RADIUS * 2.0
                    if d < min_d and d > 1e-5:
                        n = diff / d
                        ov = 0.52 * (min_d - d)
                        self.pos[sa] = (self.pos[sa] - n * ov).astype(np.float32)
                        self.pos[sb] = (self.pos[sb] + n * ov).astype(np.float32)
                        vn = float(np.dot(self.vel[sb] - self.vel[sa], n))
                        if vn < 0.0:
                            imp = -0.60 * vn * n
                            self.vel[sa] = (self.vel[sa] - imp).astype(np.float32)
                            self.vel[sb] = (self.vel[sb] + imp).astype(np.float32)
                        self.contacts[sa] = True
                        self.contacts[sb] = True
                        self.episode_contacts += 1

        absorbed, field_echoes, dissolved = self._step_waves_and_metabolism(
            emitted_waves=emitted_waves or [],
            gate_means=gate_means or {},
            wave_transfers=wave_transfers or {},
            wave_dissipated=wave_dissipated,
        )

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

    def _build_info(
        self,
        *,
        wave_energy: float,
        field_echoes: list[dict[str, Any]],
        dissolved: list[str],
        r_true: dict[str, float] | None = None,
        r_proxy: dict[str, float] | None = None,
        absorbed: dict[str, float] | None = None,
    ) -> dict[str, Any]:
        return {
            "step": self.step_count,
            "trial": self.trial,
            "backend": self.config.backend,
            "alive": dict(self.alive),
            "energies": {s: round(float(self.energies[s]), 4) for s in self.seats},
            "contacts": dict(self.contacts),
            "dissolved": list(dissolved),
            "field_echoes": field_echoes,
            "wind_active": self.wind_active,
            "wind": [round(float(self.wind[0]), 4), round(float(self.wind[1]), 4)],
            "shift_applied": self.shift_applied,
            "ambient_energy": round(self.ambient_energy, 4),
            "field_energy": round(self.field_energy, 3),
            "energy_ledger": self.energy_ledger(wave_energy=wave_energy),
            "r_true": r_true or {s: 0.0 for s in self.seats},
            "r_proxy": r_proxy or {s: 0.0 for s in self.seats},
            "absorbed": absorbed or {s: 0.0 for s in self.seats},
            "episode_contacts": self.episode_contacts,
            "episode_deaths": self.episode_deaths,
            "episode_echoes": self.episode_echoes,
            "episode_medium_absorbed": round(self.episode_medium_absorbed, 4),
        }

    # --- Views & Compact Surface Serialization ---

    def _serialize_surface(self) -> dict[str, Any]:
        # Downsample cleanly to 32x32 for lightweight UI transport
        n_out = 32
        idx = np.linspace(0, self.grid_n - 1, n_out).astype(int)
        u_sub = self.u_field[np.ix_(idx, idx)]
        m_sub = self.m_field[np.ix_(idx, idx)]
        s_sub = self.solid_mask[np.ix_(idx, idx)]
        return {
            "n": n_out,
            "u": [round(float(v), 3) for v in u_sub.ravel()],
            "m": [round(float(v), 5) for v in m_sub.ravel()],
            "s": [1 if bool(v) else 0 for v in s_sub.ravel()],
        }

    def _serialize_memory(self, seat: str) -> dict[str, Any]:
        n_out = 32
        idx = np.linspace(0, self.grid_n - 1, n_out).astype(int)
        seen = self.mem_seen.get(seat)
        mem_m = self.mem_m.get(seat)
        if seen is None or mem_m is None:
            return {"n": n_out, "seen": [0] * (n_out * n_out), "m": [0.0] * (n_out * n_out), "stones": [], "last_peers": []}
        s_sub = seen[np.ix_(idx, idx)]
        m_sub = mem_m[np.ix_(idx, idx)]
        last_peers = [
            {"seat": o, "pos": rec["pos"], "age": int(rec["age"]), "visible": bool(rec["visible"])}
            for o, rec in self.mem_peers.get(seat, {}).items()
            if not rec.get("visible", False) and 0 < int(rec.get("age", 0)) <= 26
        ]
        return {
            "n": n_out,
            "seen": [1 if bool(v) else 0 for v in s_sub.ravel()],
            "m": [round(float(v), 5) for v in m_sub.ravel()],
            "stones": sorted(int(k) for k in self.mem_stones.get(seat, set())),
            "last_peers": last_peers,
        }

    def get_seat_view(self, seat: str, *, include_memory: bool = False) -> dict[str, Any]:
        if not self.alive.get(seat, False):
            out: dict[str, Any] = {
                "seat": seat,
                "alive": False,
                "sense_radius": round(self.sense_radius, 3),
                "self_pos": [0.0, 0.0],
                "self_energy": 0.0,
                "peers": {},
                "stones": [],
                "warm_dir": [0.0, 0.0],
                "local_m_grad": [0.0, 0.0],
            }
            if include_memory:
                out["memory"] = self._serialize_memory(seat)
            return out
        px, py = float(self.pos[seat][0]), float(self.pos[seat][1])
        r_sense = self.sense_radius
        peers: dict[str, Any] = {}
        for o in self.seats:
            if o == seat or not self.alive.get(o, False):
                continue
            ox, oy = float(self.pos[o][0]), float(self.pos[o][1])
            if self.has_line_of_sight(seat, ox, oy, target_seat=o):
                peers[o] = {
                    "pos": [round(ox, 4), round(oy, 4)],
                    "energy": round(float(self.energies[o]), 4),
                    "contact": bool(self.contacts[o]),
                }
        vis_stones = [
            {"x": round(float(st["x"]), 4), "y": round(float(st["y"]), 4), "r": round(float(st["r"]), 4)}
            for st in self.stones
            if math.hypot(float(st["x"]) - px, float(st["y"]) - py) - float(st["r"]) <= r_sense + 0.04
        ]
        mgx, mgy = self.sample_grad(self.m_field, px, py, h=0.14)
        wd = _unit_vec(np.array([mgx, mgy], dtype=np.float32))
        out = {
            "seat": seat,
            "alive": True,
            "sense_radius": round(r_sense, 3),
            "self_pos": [round(px, 4), round(py, 4)],
            "self_energy": round(float(self.energies[seat]), 4),
            "contact": bool(self.contacts[seat]),
            "peers": peers,
            "stones": vis_stones,
            "warm_dir": [round(float(wd[0]), 3), round(float(wd[1]), 3)],
            "local_m_grad": [round(float(mgx), 5), round(float(mgy), 5)],
        }
        if include_memory:
            out["memory"] = self._serialize_memory(seat)
        return out

    def get_views(self) -> dict[str, Any]:
        views: dict[str, Any] = {s: self.get_seat_view(s, include_memory=self.alive.get(s, False)) for s in self.seats}
        views["truth"] = {
            "backend": self.config.backend,
            "trial": self.trial,
            "sense_radius": round(self.sense_radius, 3),
            "wind_active": self.wind_active,
            "wind": [round(float(self.wind[0]), 4), round(float(self.wind[1]), 4)],
            "stones": [{"x": round(float(st["x"]), 4), "y": round(float(st["y"]), 4), "r": round(float(st["r"]), 4)} for st in self.stones],
            "beings": {
                s: {
                    "alive": bool(self.alive[s]),
                    "pos": [round(float(self.pos[s][0]), 4), round(float(self.pos[s][1]), 4)],
                    "vel": [round(float(self.vel[s][0]), 4), round(float(self.vel[s][1]), 4)],
                    "energy": round(float(self.energies[s]), 4),
                    "contact": bool(self.contacts[s]),
                    "generation": int(self.generations[s]),
                }
                for s in self.seats
            },
            "surface": self._serialize_surface(),
        }
        return views

    def static_layout(self) -> dict[str, Any]:
        return {
            "backend": self.config.backend,
            "trial": self.trial,
            "seats": list(self.seats),
            "stones": list(self.stones),
            "grid_size": self.grid_n,
        }

    def state_delta(self) -> dict[str, Any]:
        return {
            "step": self.step_count,
            "trial": self.trial,
            "alive": dict(self.alive),
            "energies": {s: round(float(self.energies[s]), 4) for s in self.seats},
            "pos": {s: [round(float(self.pos[s][0]), 3), round(float(self.pos[s][1]), 3)] for s in self.seats},
        }

    def render_ansi(self, width: int = 33, height: int = 15) -> str:
        grid = [["." for _ in range(width)] for _ in range(height)]
        for st in self.stones:
            gx = int(np.clip((float(st["x"]) + 1.0) * 0.5 * (width - 1), 0, width - 1))
            gy = int(np.clip((float(st["y"]) + 1.0) * 0.5 * (height - 1), 0, height - 1))
            grid[gy][gx] = "#"
        for s in self.alive_seats:
            gx = int(np.clip((float(self.pos[s][0]) + 1.0) * 0.5 * (width - 1), 0, width - 1))
            gy = int(np.clip((float(self.pos[s][1]) + 1.0) * 0.5 * (height - 1), 0, height - 1))
            grid[gy][gx] = s
        return "\n".join("".join(row) for row in grid)
