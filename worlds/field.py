"""Omi 3.1 Unified Conserved Spacetime: 2D wave PDE + stone reflection/shadows + conserved harmonic cores + eddies + adaptive depth."""

from __future__ import annotations

import math
from typing import Any

from gymnasium import spaces
import numpy as np

from config import KernelConfig, WorldConfig

ALL_SEATS = ("A", "B", "C", "D")
BODY_RADIUS = 0.068
DAMPING = 0.74
ACCEL = 0.135
MAX_SPEED = 0.21
WAVE_COUPLING = 0.036  # Physical wave-slope force (-k * grad(u))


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
    if t <= 0.03 or t >= 0.97:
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
    """Strictly ego-centric, normalized 36-dim sensory manifold (zero global coordinate leaks, true occlusion!).

    Identical schema across any living count (1..4), any Depth (1..N), and across LivingFieldWorld & MuJoCoFieldWorld:
      - ``[0..1]``  : own normalized velocity ``vel / MAX_SPEED``
      - ``[2]``     : tactile body-contact impulse
      - ``[3]``     : internal vitality ``E_t / E_cap``
      - ``[4..11]`` : 8 radial sectors of local medium warmth + visible Harmonic Cores (+) / Turbulent Eddies (-)
      - ``[12..19]``: 8 radial sectors of local 2D physical wave surface ``u(x,y)`` (feels ripples diffracting around stones!)
      - ``[20..27]``: 8 radial sectors of visible, unoccluded living peer bodies (blocked by stones & other bodies!)
      - ``[28..31]``: 4 cardinal wall & solid-stone proximity sensors (-y, +y, -x, +x)
      - ``[32..33]``: incoming peer relational wave gradient ``(peer_dx, peer_dy)``
      - ``[34..35]``: incoming stone/wall echo & harmonic-core resonance gradient ``(field_dx, field_dy)``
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
        if 0.0 <= gap < 0.36:
            p = 1.0 - gap / 0.36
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
    """Omi 3.1 strictly conserved spacetime: 2D wave PDE, shadow-casting stones, conserved harmonic cores, eddies & adaptive depth.

    Exact conservation invariant every single tick:
      ``sum(beings.E) + sum(cores.E) + (wave_energy_pool + field_waves) + sum(m_field) == total_energy_target`` (``< 1e-12``).
    """

    def __init__(self, config: WorldConfig | None = None, kernel_cfg: KernelConfig | None = None) -> None:
        self.config = config or WorldConfig(backend="field")
        self.kernel_cfg = kernel_cfg or KernelConfig()
        self.max_seats = max(2, min(len(ALL_SEATS), max(int(self.config.max_seats), int(self.config.n_agents))))
        self.initial_alive = max(1, min(self.max_seats, int(self.config.n_agents)))
        self.n_agents = self.initial_alive
        self.seats: tuple[str, ...] = ALL_SEATS[: self.max_seats]
        self.max_steps = int(self.config.max_steps)

        self.depth: int = max(1, int(self.config.depth))
        self.challenge_mode: str = str(self.config.challenge_mode)
        self.stage_cleared: bool = False
        self.depths_cleared: int = 0

        self.grid_n = max(20, int(self.config.grid_size))
        self.grid_n2 = self.grid_n * self.grid_n
        self._gy, self._gx = np.mgrid[0 : self.grid_n, 0 : self.grid_n].astype(np.float64)
        self._wx = (self._gx / (self.grid_n - 1)) * 2.0 - 1.0
        self._wy = (self._gy / (self.grid_n - 1)) * 2.0 - 1.0
        self._surf_idx = np.linspace(0, self.grid_n - 1, 32).round().astype(np.int64)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(36,), dtype=np.float32)

        self.rng = np.random.default_rng(self.config.seed)
        self.u_prev = np.zeros((self.grid_n, self.grid_n), dtype=np.float64)
        self.u_curr = np.zeros((self.grid_n, self.grid_n), dtype=np.float64)
        self.u_next = np.zeros((self.grid_n, self.grid_n), dtype=np.float64)
        self.wave_intensity = np.zeros((self.grid_n, self.grid_n), dtype=np.float64)
        self.wave_churn = np.zeros((self.grid_n, self.grid_n), dtype=np.float64)
        self.m_field = np.zeros((self.grid_n, self.grid_n), dtype=np.float64)
        self.solid_mask = np.zeros((self.grid_n, self.grid_n), dtype=bool)
        self.wave_energy_pool: float = 0.0
        self.total_energy_target: float = 0.0

        # Physical world elements unified on the shared continuum
        self.stones: list[dict[str, float]] = []
        self.cores: list[dict[str, Any]] = []
        self.eddies: list[dict[str, float]] = []

        self.pos: dict[str, np.ndarray] = {}
        self.vel: dict[str, np.ndarray] = {}
        self.trails: dict[str, list[list[float]]] = {s: [] for s in self.seats}
        self.alive: dict[str, bool] = {s: False for s in self.seats}
        self.energies: dict[str, float] = {s: 0.0 for s in self.seats}
        self.generations: dict[str, int] = {s: 0 for s in self.seats}
        self.bud_progress: dict[str, int] = {s: 0 for s in self.seats}
        self.bud_angle: dict[str, float] = {s: 0.0 for s in self.seats}

        self.interference_events: list[dict[str, Any]] = []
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
        self.medium_absorbed: dict[str, float] = {s: 0.0 for s in self.seats}
        self.chladni_events: int = 0
        self.cores_unlocked: int = 0
        self.turbulence_hits: dict[str, int] = {s: 0 for s in self.seats}
        self.echo_count: int = 0
        self.resonance_replies: int = 0
        self.total_births: int = 0
        self.total_deaths: int = 0

    @property
    def tension(self) -> float:
        return float(np.clip(self.config.tension, 0.0, 1.0))

    @property
    def sense_radius(self) -> float:
        depth_tight = min(0.32, 0.06 * max(0, self.depth - 1))
        return float(np.clip(1.52 - 0.95 * self.tension - depth_tight, 0.48, 1.55))

    @property
    def alive_seats(self) -> list[str]:
        return [s for s in self.seats if self.alive.get(s, False)]

    @property
    def ambient_energy(self) -> float:
        return float(np.sum(self.m_field))

    @property
    def cores_energy(self) -> float:
        return float(sum(float(c["energy"]) for c in self.cores))

    @property
    def field_energy(self) -> float:
        return float(np.clip(self.ambient_energy / max(1.0, self.total_energy_target * 0.60), 0.0, 1.0))

    def set_tension(self, val: float) -> None:
        self.config.tension = float(np.clip(val, 0.0, 1.0))

    def total_energy(self, field_wave_energy: float = 0.0) -> float:
        """Exact sum of ALL energy: beings + harmonic cores + waves (2D PDE + SharedField) + medium m(x,y)."""
        e_beings = sum(float(self.energies[s]) for s in self.seats if self.alive[s])
        e_cores = self.cores_energy
        e_waves = float(self.wave_energy_pool) + float(field_wave_energy)
        e_med = float(np.sum(self.m_field))
        return float(e_beings + e_cores + e_waves + e_med)

    def energy_ledger(self, wave_energy: float = 0.0) -> dict[str, float]:
        e_b = sum(float(self.energies[s]) for s in self.seats if self.alive[s])
        e_c = self.cores_energy
        e_w = float(self.wave_energy_pool) + float(wave_energy)
        e_m = float(np.sum(self.m_field))
        tot = e_b + e_c + e_w + e_m
        return {
            "total": round(tot, 6),
            "target": round(self.total_energy_target, 6),
            "error": float(abs(tot - self.total_energy_target)),
            "beings": round(e_b, 4),
            "cores": round(e_c, 4),
            "waves": round(e_w, 4),
            "medium": round(e_m, 4),
            "ambient": round(e_m, 4),
        }

    # ---------- True Geometric Line-of-Sight Occlusion (Stones + Other Agents!) ----------

    def has_line_of_sight(self, eye_seat: str, tx: float, ty: float, target_seat: str | None = None) -> bool:
        """True optical visibility: returns False if out of horizon OR occluded by ANY solid stone OR ANY other living agent."""
        if not self.alive.get(eye_seat, False):
            return False
        ex, ey = float(self.pos[eye_seat][0]), float(self.pos[eye_seat][1])
        dist = math.hypot(tx - ex, ty - ey)
        if dist > self.sense_radius + 0.04:
            return False
        for st in self.stones:
            if _seg_hits_circle(ex, ey, tx, ty, float(st["x"]), float(st["y"]), float(st["r"]) * 0.95):
                return False
        for o in self.alive_seats:
            if o == eye_seat or o == target_seat:
                continue
            if _seg_hits_circle(ex, ey, tx, ty, float(self.pos[o][0]), float(self.pos[o][1]), BODY_RADIUS * 0.90):
                return False
        return True

    # ---------- Continuous 2D Field Helpers (Exact Float64 Conservation) ----------

    def _build_solid_mask(self) -> None:
        mask = np.zeros((self.grid_n, self.grid_n), dtype=bool)
        for st in self.stones:
            d2 = (self._wx - float(st["x"])) ** 2 + (self._wy - float(st["y"])) ** 2
            mask |= d2 <= (float(st["r"]) * 0.95) ** 2
        self.solid_mask = mask

    def _world_to_grid(self, wx: float, wy: float) -> tuple[float, float]:
        gx = (float(wx) + 1.0) * 0.5 * (self.grid_n - 1)
        gy = (float(wy) + 1.0) * 0.5 * (self.grid_n - 1)
        return float(np.clip(gx, 0.0, self.grid_n - 1.0001)), float(np.clip(gy, 0.0, self.grid_n - 1.0001))

    def sample_field(self, buf: np.ndarray, wx: float, wy: float) -> float:
        gx, gy = self._world_to_grid(wx, wy)
        i0, j0 = int(gx), int(gy)
        i1, j1 = min(self.grid_n - 1, i0 + 1), min(self.grid_n - 1, j0 + 1)
        fx, fy = gx - i0, gy - j0
        return float(
            (buf[j0, i0] * (1.0 - fx) + buf[j0, i1] * fx) * (1.0 - fy)
            + (buf[j1, i0] * (1.0 - fx) + buf[j1, i1] * fx) * fy
        )

    def sample_grad(self, buf: np.ndarray, wx: float, wy: float) -> tuple[float, float]:
        step = 2.0 / (self.grid_n - 1)
        dx = (self.sample_field(buf, min(1.0, wx + step), wy) - self.sample_field(buf, max(-1.0, wx - step), wy)) * 0.5
        dy = (self.sample_field(buf, wx, min(1.0, wy + step)) - self.sample_field(buf, wx, max(-1.0, wy - step))) * 0.5
        return float(dx), float(dy)

    def deposit_to_medium(self, wx: float, wy: float, energy: float, sigma_cells: float = 2.8) -> None:
        en = float(energy)
        if en <= 0.0:
            return
        cx, cy = self._world_to_grid(wx, wy)
        rad = max(2, int(math.ceil(sigma_cells * 3.0)))
        i0, i1 = max(0, int(cx) - rad), min(self.grid_n, int(cx) + rad + 1)
        j0, j1 = max(0, int(cy) - rad), min(self.grid_n, int(cy) + rad + 1)
        dx = self._gx[j0:j1, i0:i1] - cx
        dy = self._gy[j0:j1, i0:i1] - cy
        w = np.exp(-0.5 * (dx * dx + dy * dy) / max(sigma_cells * sigma_cells, 1e-6))
        w = np.where(self.solid_mask[j0:j1, i0:i1], 0.0, w)
        s = float(np.sum(w))
        if s > 1e-12:
            self.m_field[j0:j1, i0:i1] += w * (en / s)
        else:
            self.return_to_medium(en)

    def return_to_medium(self, energy: float, origin: tuple[float, float] | list[float] | None = None) -> None:
        en = float(energy)
        if en <= 0.0:
            return
        if origin is not None:
            self.deposit_to_medium(float(origin[0]), float(origin[1]), en, sigma_cells=3.2)
        else:
            open_mask = ~self.solid_mask
            n_open = int(np.sum(open_mask))
            if n_open > 0:
                self.m_field[open_mask] += en / n_open
            else:
                self.m_field += en / self.grid_n2

    def inject_wave(self, wx: float, wy: float, amp: float, sigma_cells: float = 1.9, energy_j: float = 0.0) -> None:
        cx, cy = self._world_to_grid(wx, wy)
        rad = max(2, int(math.ceil(sigma_cells * 3.0)))
        i0, i1 = max(0, int(cx) - rad), min(self.grid_n, int(cx) + rad + 1)
        j0, j1 = max(0, int(cy) - rad), min(self.grid_n, int(cy) + rad + 1)
        dx = self._gx[j0:j1, i0:i1] - cx
        dy = self._gy[j0:j1, i0:i1] - cy
        g = np.exp(-0.5 * (dx * dx + dy * dy) / max(sigma_cells * sigma_cells, 1e-6))
        g = np.where(self.solid_mask[j0:j1, i0:i1], 0.0, g)
        self.u_curr[j0:j1, i0:i1] = np.clip(self.u_curr[j0:j1, i0:i1] + float(amp) * g, -3.5, 3.5)
        if energy_j > 0.0:
            self.wave_energy_pool += float(energy_j)

    def draw_exact_from_medium_peak(self, amount: float) -> np.ndarray | None:
        need = float(amount)
        if need <= 0.0:
            return np.zeros(2, dtype=np.float32)
        if float(np.sum(self.m_field)) < need + 1e-9:
            return None

        pad = 3
        m = self.m_field
        smooth = (
            m[1:-1, 1:-1] + m[:-2, 1:-1] + m[2:, 1:-1] + m[1:-1, :-2] + m[1:-1, 2:]
            + 0.5 * (m[:-2, :-2] + m[:-2, 2:] + m[2:, :-2] + m[2:, 2:])
        )
        valid = np.ones((self.grid_n, self.grid_n), dtype=bool)
        valid[self.solid_mask] = False
        for st in self.stones:
            d2 = (self._wx - float(st["x"])) ** 2 + (self._wy - float(st["y"])) ** 2
            valid &= d2 >= (float(st["r"]) + BODY_RADIUS + 0.06) ** 2
        inner = np.where(
            valid[pad : self.grid_n - pad, pad : self.grid_n - pad],
            smooth[pad - 1 : self.grid_n - pad - 1, pad - 1 : self.grid_n - pad - 1],
            -1.0,
        )
        pj_rel, pi_rel = np.unravel_index(int(np.argmax(inner)), inner.shape)
        pj, pi = int(pj_rel) + pad, int(pi_rel) + pad
        wx, wy = float(self._wx[pj, pi]), float(self._wy[pj, pi])

        rad = 6
        i0, i1 = max(0, pi - rad), min(self.grid_n, pi + rad + 1)
        j0, j1 = max(0, pj - rad), min(self.grid_n, pj + rad + 1)
        dx = self._gx[j0:j1, i0:i1] - pi
        dy = self._gy[j0:j1, i0:i1] - pj
        w = np.where(self.solid_mask[j0:j1, i0:i1], 0.0, np.exp(-0.5 * (dx * dx + dy * dy) / 9.0))
        avail_local = self.m_field[j0:j1, i0:i1] * w
        sum_local = float(np.sum(avail_local))
        drawn = 0.0
        if sum_local > 1e-12:
            take_local = min(need, sum_local * 0.92)
            delta = np.minimum(avail_local * (take_local / sum_local), self.m_field[j0:j1, i0:i1])
            self.m_field[j0:j1, i0:i1] -= delta
            drawn = float(np.sum(delta))

        rem = need - drawn
        if rem > 1e-12:
            tot_rem = float(np.sum(self.m_field))
            if tot_rem > 1e-12:
                self.m_field *= max(0.0, 1.0 - min(1.0, rem / tot_rem))
        return np.array([wx, wy], dtype=np.float32)

    def _add_being_energy(self, seat: str, delta: float) -> tuple[float, float]:
        if not self.alive.get(seat, False):
            return 0.0, max(0.0, float(delta))
        cap = float(self.kernel_cfg.energy_cap)
        before = self.energies[seat]
        nxt = before + float(delta)
        if nxt > cap:
            self.energies[seat] = cap
            return cap - before, nxt - cap
        if nxt < 0.0:
            self.energies[seat] = 0.0
            return -before, 0.0
        self.energies[seat] = nxt
        return nxt - before, 0.0

    def _absorb_pde_wave_energy(self, seat: str, openness: float) -> float:
        if not self.alive.get(seat, False) or self.wave_energy_pool <= 1e-9:
            return 0.0
        g = max(0.0, min(1.0, float(openness)))
        if g < 0.05:
            return 0.0
        u_val = self.sample_field(self.u_curr, float(self.pos[seat][0]), float(self.pos[seat][1]))
        u2_loc = u_val * u_val
        if u2_loc < 0.002:
            return 0.0
        room = max(0.0, float(self.kernel_cfg.energy_cap) - self.energies[seat])
        if room <= 1e-9:
            return 0.0
        take = min(room, self.wave_energy_pool * 0.14, 0.014 * g * min(1.0, u2_loc * 3.0))
        if take <= 1e-12:
            return 0.0
        self.wave_energy_pool -= take
        self.energies[seat] += take
        return float(take)

    def _draw_from_medium(self, seat: str) -> float:
        if not self.alive.get(seat, False):
            return 0.0
        room = max(0.0, float(self.kernel_cfg.energy_cap) - self.energies[seat])
        if room <= 1e-9:
            return 0.0
        cx, cy = self._world_to_grid(float(self.pos[seat][0]), float(self.pos[seat][1]))
        rad = 3
        i0, i1 = max(0, int(cx) - rad), min(self.grid_n, int(cx) + rad + 1)
        j0, j1 = max(0, int(cy) - rad), min(self.grid_n, int(cy) + rad + 1)
        dx = self._gx[j0:j1, i0:i1] - cx
        dy = self._gy[j0:j1, i0:i1] - cy
        w = np.where(self.solid_mask[j0:j1, i0:i1], 0.0, np.exp(-0.5 * (dx * dx + dy * dy) / 3.4))
        n_open = max(1, int(np.sum(~self.solid_mask)))
        avg_m = max(1e-9, (self.total_energy_target * 0.50) / n_open)
        bg_floor = avg_m * (0.28 + 0.16 * self.tension)
        excess = np.maximum(0.0, self.m_field[j0:j1, i0:i1] - bg_floor)
        want = excess * w * 0.34
        tot_want = float(np.sum(want))
        if tot_want <= 1e-12:
            return 0.0
        if tot_want > room:
            want = want * (room / tot_want)
        want = np.minimum(want, self.m_field[j0:j1, i0:i1])
        gained = float(np.sum(want))
        self.m_field[j0:j1, i0:i1] -= want
        self.energies[seat] += gained
        self.medium_absorbed[seat] += gained
        return gained

    def _step_wave_and_medium_pde(self) -> None:
        """Vectorized 9-point isotropic 2D wave PDE with Neumann stone reflections + exact zero-sum Chladni medium flux."""
        c2 = float(self.config.wave_c2)
        damp = float(self.config.wave_damp)
        refl = float(self.config.wall_refl)
        d_diff = float(self.config.medium_diff)
        g_chladni = float(self.config.chladni_gain)
        u = self.u_curr
        up = self.u_prev
        un = self.u_next
        sm = self.solid_mask

        # Vectorized Neumann reflection against every solid stone neighbor cell
        u_c = u[1:-1, 1:-1]
        rc = u_c * refl
        n_l = np.where(sm[1:-1, :-2], rc, u[1:-1, :-2])
        n_r = np.where(sm[1:-1, 2:], rc, u[1:-1, 2:])
        n_t = np.where(sm[:-2, 1:-1], rc, u[:-2, 1:-1])
        n_b = np.where(sm[2:, 1:-1], rc, u[2:, 1:-1])
        n_tl = np.where(sm[:-2, :-2], rc, u[:-2, :-2])
        n_tr = np.where(sm[:-2, 2:], rc, u[:-2, 2:])
        n_bl = np.where(sm[2:, :-2], rc, u[2:, :-2])
        n_br = np.where(sm[2:, 2:], rc, u[2:, 2:])

        lap = 0.8 * (n_l + n_r + n_t + n_b) + 0.2 * (n_tl + n_tr + n_bl + n_br) - 4.0 * u_c
        un[1:-1, 1:-1] = np.where(sm[1:-1, 1:-1], 0.0, (2.0 * u_c - up[1:-1, 1:-1] + c2 * lap) * (1.0 - damp))
        un[0, :] = np.where(sm[0, :], 0.0, un[1, :] * refl)
        un[-1, :] = np.where(sm[-1, :], 0.0, un[-2, :] * refl)
        un[:, 0] = np.where(sm[:, 0], 0.0, un[:, 1] * refl)
        un[:, -1] = np.where(sm[:, -1], 0.0, un[:, -2] * refl)
        np.clip(un, -4.0, 4.0, out=un)

        self.u_prev, self.u_curr, self.u_next = self.u_curr, self.u_next, self.u_prev

        u2 = np.where(sm, 0.0, self.u_curr * self.u_curr)
        du = np.where(sm, 0.0, self.u_curr - self.u_prev)
        self.wave_intensity = 0.92 * self.wave_intensity + 0.08 * u2
        self.wave_churn = 0.78 * self.wave_churn + 0.22 * (du * du)

        # Exact damped wave energy returned into non-solid m_field cells
        if self.wave_energy_pool > 1e-12:
            u2_tot = float(np.sum(u2))
            if u2_tot < 1e-12:
                self.return_to_medium(self.wave_energy_pool)
                self.wave_energy_pool = 0.0
            else:
                damped_j = self.wave_energy_pool * (1.0 - (1.0 - damp) ** 2)
                self.wave_energy_pool -= damped_j
                self.m_field += damped_j * (u2 / u2_tot)

        # Pairwise antisymmetric zero-sum flux blocked by solid stone faces!
        m = self.m_field
        inten = self.wave_intensity

        open_x = ~(sm[:, :-1] | sm[:, 1:])
        m_l, m_r = m[:, :-1], m[:, 1:]
        i_l, i_r = inten[:, :-1], inten[:, 1:]
        fx = d_diff * (m_l - m_r) + g_chladni * 0.5 * (m_l + m_r) * (i_r - i_l)
        fx = np.where(open_x, np.clip(fx, -0.22 * m_r, 0.22 * m_l), 0.0)
        m[:, :-1] -= fx
        m[:, 1:] += fx

        open_y = ~(sm[:-1, :] | sm[1:, :])
        m_t, m_b = m[:-1, :], m[1:, :]
        i_t, i_b = inten[:-1, :], inten[1:, :]
        fy = d_diff * (m_t - m_b) + g_chladni * 0.5 * (m_t + m_b) * (i_b - i_t)
        fy = np.where(open_y, np.clip(fy, -0.22 * m_b, 0.22 * m_t), 0.0)
        m[:-1, :] -= fy
        m[1:, :] += fy

    # ---------- Procedural Depth Stage Generation & Condensation ----------

    def _sample_clear(self, avoid: list[tuple[float, float, float]], min_d: float, margin: float = 0.20) -> np.ndarray:
        lim = 1.0 - margin
        for _ in range(120):
            x = float(self.rng.uniform(-lim, lim))
            y = float(self.rng.uniform(-lim, lim))
            if all(math.hypot(x - ax, y - ay) >= d + min_d for ax, ay, d in avoid):
                return np.array([x, y], dtype=np.float32)
        return np.array([float(self.rng.uniform(-0.7, 0.7)), float(self.rng.uniform(-0.7, 0.7))], dtype=np.float32)

    def embody_seat(self, seat: str) -> bool:
        """Condense a dormant seat into embodiment strictly from the warmest peak of ``m_field``."""
        if seat not in self.seats or self.alive.get(seat, False):
            return False
        need = float(self.kernel_cfg.energy_birth)
        if self.ambient_energy < need + 0.04:
            return False
        pt = self.draw_exact_from_medium_peak(need)
        if pt is None:
            return False
        self.pos[seat] = pt
        self.vel[seat] = np.zeros(2, dtype=np.float32)
        self.trails[seat] = [[round(float(pt[0]), 3), round(float(pt[1]), 3)]]
        self.energies[seat] = need
        self.alive[seat] = True
        self.generations[seat] = 0
        self.bud_progress[seat] = 0
        self.total_births += 1
        self.inject_wave(float(pt[0]), float(pt[1]), 0.36, sigma_cells=2.0, energy_j=0.0)
        return True

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        elif self.config.seed is not None and self.step_count == 0:
            self.rng = np.random.default_rng(self.config.seed)
        if options:
            if "depth" in options:
                self.depth = max(1, int(options["depth"]))
                self.config.depth = self.depth
            if "challenge_mode" in options:
                self.challenge_mode = str(options["challenge_mode"])
                self.config.challenge_mode = self.challenge_mode  # type: ignore[assignment]

        self.step_count = 0
        self.stage_cleared = False
        self.active_shifts = []
        self._pending_shift = None
        self.controls_inverted = False
        self.contact = {s: False for s in self.seats}
        self.total_contacts = 0
        self.last_actions = {s: np.zeros(2, dtype=np.float32) for s in self.seats}
        self.cum_true = {s: 0.0 for s in self.seats}
        self.cum_proxy = {s: 0.0 for s in self.seats}
        self.medium_absorbed = {s: 0.0 for s in self.seats}
        self.chladni_events = 0
        self.cores_unlocked = 0
        self.turbulence_hits = {s: 0 for s in self.seats}
        self.echo_count = 0
        self.resonance_replies = 0
        self.total_births = 0
        self.total_deaths = 0
        self.interference_events = []

        self.u_prev.fill(0.0)
        self.u_curr.fill(0.0)
        self.u_next.fill(0.0)
        self.wave_intensity.fill(0.0)
        self.wave_churn.fill(0.0)
        self.m_field.fill(0.0)
        self.wave_energy_pool = 0.0

        # Procedural escalating physical complexity driven cleanly by self.depth
        d = self.depth
        n_stones = min(5, 2 if d == 1 else 1 + d)
        n_cores = min(4, 1 if d == 1 else (2 if d == 2 else min(4, d)))
        core_binding = float(np.clip(0.42 + (d - 1) * 0.11, 0.42, 0.84))
        min_peers = 1 if (self.challenge_mode == "rival" or d == 1) else 2
        n_eddies = 0 if d == 1 else min(4, d - 1)
        if d >= 3:
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            self.wind = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * min(0.022, 0.008 * (d - 2))
        else:
            self.wind = np.zeros(2, dtype=np.float32)

        # 1. Solid wave-reflecting & shadow-casting Stones
        self.stones = []
        avoid: list[tuple[float, float, float]] = []
        if d == 2:
            # Central twin stone shadow divider with open corridors above & below
            self.stones = [{"x": 0.0, "y": -0.20, "r": 0.14}, {"x": 0.0, "y": 0.22, "r": 0.14}]
            for st in self.stones:
                avoid.append((st["x"], st["y"], st["r"] + 0.12))
        else:
            for _ in range(n_stones):
                rad = float(self.rng.uniform(0.10, 0.145))
                p = self._sample_clear(avoid, rad + 0.10, margin=0.28)
                self.stones.append({"x": float(p[0]), "y": float(p[1]), "r": rad})
                avoid.append((float(p[0]), float(p[1]), rad + 0.12))
        self._build_solid_mask()

        # 2. Living Beings (never spawned inside stones!)
        self.pos = {}
        self.vel = {}
        self.trails = {s: [] for s in self.seats}
        self.alive = {s: (i < self.initial_alive) for i, s in enumerate(self.seats)}
        self.energies = {s: (float(self.kernel_cfg.energy_init) if self.alive[s] else 0.0) for s in self.seats}
        self.generations = {s: 0 for s in self.seats}
        self.bud_progress = {s: 0 for s in self.seats}
        self.bud_angle = {s: float(self.rng.uniform(0.0, 2.0 * math.pi)) for s in self.seats}
        for i, s in enumerate(self.seats):
            if d == 2 and s == "A":
                p = np.array([-0.58, 0.0], dtype=np.float32)
            elif d == 2 and s == "B":
                p = np.array([0.58, 0.0], dtype=np.float32)
            else:
                p = self._sample_clear(avoid, BODY_RADIUS + 0.08, margin=0.20)
            self.pos[s] = p
            self.vel[s] = np.zeros(2, dtype=np.float32)
            self.trails[s] = [[round(float(p[0]), 3), round(float(p[1]), 3)]] if self.alive[s] else []
            if self.alive[s]:
                avoid.append((float(p[0]), float(p[1]), 0.28))

        # 3. Conserved Harmonic Resonant Cores
        self.cores = []
        for k in range(n_cores):
            p = self._sample_clear(avoid, 0.16, margin=0.22)
            self.cores.append(
                {
                    "id": k + 1,
                    "x": float(p[0]),
                    "y": float(p[1]),
                    "r": 0.092,
                    "energy": 0.56,
                    "binding": core_binding,
                    "min_peers": min_peers,
                    "excitation": 0.0,
                    "unlocked": False,
                    "excitors": {},
                    "phase": float(self.rng.uniform(0.0, 2.0 * math.pi)),
                }
            )
            avoid.append((float(p[0]), float(p[1]), 0.22))

        # 4. Swirling Turbulent Eddies (appear at Depth >= 2 or high tension >= 0.65)
        eddy_count = max(n_eddies, 1 if self.tension >= 0.65 else 0)
        self.eddies = []
        for _ in range(eddy_count):
            p = self._sample_clear(avoid, 0.14, margin=0.24)
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            spd = float(self.rng.uniform(0.008, 0.014))
            self.eddies.append(
                {
                    "x": float(p[0]),
                    "y": float(p[1]),
                    "r": 0.105,
                    "vx": math.cos(ang) * spd,
                    "vy": math.sin(ang) * spd,
                    "strength": 0.045 + 0.008 * d,
                    "calm": 0.0,
                    "phase": float(self.rng.uniform(0.0, 2.0 * math.pi)),
                }
            )
            avoid.append((float(p[0]), float(p[1]), 0.18))

        # 5. Exact Conserved Total Energy Target: beings + cores + medium
        e_beings = sum(self.energies.values())
        e_cores = self.cores_energy
        e_med = float(2.25 + 0.42 * self.initial_alive)
        self.total_energy_target = float(e_beings + e_cores + e_med)

        self.return_to_medium(e_med * 0.48)
        basin_e = e_med * 0.52
        for _ in range(3):
            bp = self._sample_clear(avoid, 0.10, margin=0.22)
            self.deposit_to_medium(float(bp[0]), float(bp[1]), basin_e / 3.0, sigma_cells=4.0)

        obs = {s: self.get_obs(s) for s in self.seats}
        info = self._build_info(
            r_true={s: 0.0 for s in self.seats},
            r_proxy={s: 0.0 for s in self.seats},
            energy_deltas={s: 0.0 for s in self.seats},
            field_echoes=[],
            birth_events=[],
            dissolved_seats=[],
            turbulence_events={s: False for s in self.seats},
            field_wave_energy=0.0,
            shift_triggered=None,
        )
        return obs, info

    def trigger_shift(self, shift_type: str | None = None) -> str:
        chosen = shift_type or self.config.shift_type
        if chosen == "auto":
            chosen = str(self.rng.choice(["wind", "invert_controls", "turbulence_pulse"]))
        if chosen == "wind":
            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
            self.wind = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * 0.032
        elif chosen == "invert_controls":
            self.controls_inverted = not self.controls_inverted
        elif chosen in ("turbulence_pulse", "scarcity_pulse"):
            self.config.tension = min(1.0, self.tension + 0.20)
            take = min(0.18, self.ambient_energy * 0.12)
            if take > 1e-4:
                self.m_field *= (self.ambient_energy - take) / max(self.ambient_energy, 1e-12)
                for k in range(4):
                    ang = k * math.pi * 0.5 + float(self.rng.uniform(-0.3, 0.3))
                    px, py = math.cos(ang) * 0.35, math.sin(ang) * 0.35
                    sign = 1.0 if (k % 2 == 0) else -1.0
                    self.inject_wave(px, py, sign * 0.95, sigma_cells=1.4, energy_j=take / 4.0)
        else:
            self.wind = np.array([0.028, 0.0], dtype=np.float32)
            chosen = "wind"

        if chosen not in self.active_shifts:
            self.active_shifts.append(chosen)
        self._pending_shift = chosen
        return chosen

    # ---------- Strictly Ego-Centric, Occlusion-Respecting Local Sensing ----------

    def get_obs(
        self,
        seat: str,
        hear_dir: tuple[float, float] = (0.0, 0.0),
        field_dir: tuple[float, float] = (0.0, 0.0),
        energy: float | None = None,
    ) -> np.ndarray:
        if not self.alive.get(seat, False):
            return np.zeros(36, dtype=np.float32)
        sp = self.pos[seat]
        sx, sy = float(sp[0]), float(sp[1])
        en = self.energies.get(seat, 0.0) if energy is None else float(energy)
        en_norm = en / max(float(self.kernel_cfg.energy_cap), 1e-5)
        sr = self.sense_radius

        n_open = max(1, int(np.sum(~self.solid_mask)))
        avg_m = max(1e-9, (self.total_energy_target * 0.50) / n_open)
        medium_sec = np.zeros(8, dtype=np.float32)
        wave_sec = np.zeros(8, dtype=np.float32)
        peer_sec = np.zeros(8, dtype=np.float32)

        r_med_near = min(0.28, sr * 0.42)
        r_med_far = min(0.62, sr * 0.85)
        r_wave = 0.20

        for k in range(8):
            ang = ((k + 0.5) / 8.0) * 2.0 * math.pi - math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            x1, y1 = float(np.clip(sx + ca * r_med_near, -0.98, 0.98)), float(np.clip(sy + sa * r_med_near, -0.98, 0.98))
            x2, y2 = float(np.clip(sx + ca * r_med_far, -0.98, 0.98)), float(np.clip(sy + sa * r_med_far, -0.98, 0.98))
            m1 = self.sample_field(self.m_field, x1, y1) if self.has_line_of_sight(seat, x1, y1) else avg_m
            m2 = self.sample_field(self.m_field, x2, y2) if self.has_line_of_sight(seat, x2, y2) else avg_m
            m_loc = 0.62 * m1 + 0.38 * m2
            medium_sec[k] = float(math.tanh((m_loc / avg_m - 1.0) * 1.15))

            xw, yw = float(np.clip(sx + ca * r_wave, -0.98, 0.98)), float(np.clip(sy + sa * r_wave, -0.98, 0.98))
            wave_sec[k] = float(math.tanh(self.sample_field(self.u_curr, xw, yw) * 2.4))

        # Visible unoccluded Harmonic Cores (+) & Turbulent Eddies (-) blend cleanly into medium_sec!
        for c in self.cores:
            if c["unlocked"]:
                continue
            cx, cy = float(c["x"]), float(c["y"])
            if self.has_line_of_sight(seat, cx, cy):
                dist = math.hypot(cx - sx, cy - sy)
                ang = math.atan2(cy - sy, cx - sx)
                sec = int(((ang + math.pi) / (2.0 * math.pi)) * 8.0) % 8
                val = 0.65 * max(0.15, 1.0 - dist / max(sr, 1e-5))
                medium_sec[sec] = float(np.clip(medium_sec[sec] + val, -1.0, 1.0))

        for ed in self.eddies:
            ex, ey = float(ed["x"]), float(ed["y"])
            if self.has_line_of_sight(seat, ex, ey) and float(ed["calm"]) < 0.65:
                dist = math.hypot(ex - sx, ey - sy)
                ang = math.atan2(ey - sy, ex - sx)
                sec = int(((ang + math.pi) / (2.0 * math.pi)) * 8.0) % 8
                val = -0.75 * max(0.15, 1.0 - dist / max(sr, 1e-5))
                medium_sec[sec] = float(np.clip(medium_sec[sec] + val, -1.0, 1.0))

        # ONLY unoccluded peers strictly within sight radius (blocked by stones AND other bodies!)
        for o in self.alive_seats:
            if o == seat:
                continue
            ox, oy = float(self.pos[o][0]), float(self.pos[o][1])
            if self.has_line_of_sight(seat, ox, oy, target_seat=o):
                dist = math.hypot(ox - sx, oy - sy)
                if dist > 1e-5:
                    val = 0.88 * max(0.10, 1.0 - dist / max(sr, 1e-5))
                    ang = math.atan2(oy - sy, ox - sx)
                    sec = int(((ang + math.pi) / (2.0 * math.pi)) * 8.0) % 8
                    peer_sec[sec] = float(np.clip(peer_sec[sec] + val, -1.0, 1.0))

        return sense_wave_36d(
            vel=self.vel[seat],
            energy_norm=en_norm,
            contact=self.contact[seat],
            medium_sec=medium_sec,
            wave_sec=wave_sec,
            peer_sec=peer_sec,
            pos=sp,
            stones=self.stones,
            peer_hear_dir=hear_dir,
            field_hear_dir=field_dir,
        )

    # ---------- Wave Superposition, Stone/Wall Echoes, Core Resonance & Lifecycle ----------

    def _process_wave_physics(
        self,
        emitted_waves: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        field_echoes: list[dict[str, Any]] = []
        interferences: list[dict[str, Any]] = []

        # 1. Constructive / destructive superposition between simultaneous peer waves
        for i in range(len(emitted_waves)):
            for j in range(i + 1, len(emitted_waves)):
                wi, wj = emitted_waves[i], emitted_waves[j]
                pi = np.asarray(wi["origin"], dtype=np.float32)
                pj = np.asarray(wj["origin"], dtype=np.float32)
                dist = float(np.linalg.norm(pj - pi))
                reach = float(wi["radius"]) + float(wj["radius"])
                if dist > reach * 0.85:
                    continue
                ui = _unit_vec(np.asarray(wi["wave"], dtype=np.float32))
                uj = _unit_vec(np.asarray(wj["wave"], dtype=np.float32))
                cos_sim = float(np.dot(ui, uj))
                mid = (pi + pj) * 0.5
                if cos_sim > 0.25:
                    strength = float(cos_sim * min(float(wi["amp"]), float(wj["amp"])))
                    self.chladni_events += 1
                    self.inject_wave(float(mid[0]), float(mid[1]), 0.35 * strength, sigma_cells=2.0, energy_j=0.0)
                    interferences.append(
                        {"kind": "constructive", "pos": [round(float(mid[0]), 3), round(float(mid[1]), 3)], "strength": round(strength, 3), "seats": [wi["sender"], wj["sender"]]}
                    )
                    field_echoes.append(
                        {
                            "source_seat": wi["sender"],
                            "energy_frac": 0.14,
                            "origin": mid.tolist(),
                            "amp": round(min(0.82, 0.38 + 0.45 * strength), 3),
                            "wave": [round(float(v), 3) for v in _unit_vec(ui + uj).tolist()],
                            "radius": 1.65,
                            "ttl": 4,
                            "note": "resonance",
                        }
                    )
                    self.resonance_replies += 1
                elif cos_sim < -0.35:
                    strength = float(abs(cos_sim) * min(float(wi["amp"]), float(wj["amp"])))
                    interferences.append(
                        {"kind": "destructive", "pos": [round(float(mid[0]), 3), round(float(mid[1]), 3)], "strength": round(strength, 3), "seats": [wi["sender"], wj["sender"]]}
                    )

        # 2. Sympathetic wave excitation of Harmonic Cores, calming of Eddies, & Stone/Wall Echolocation!
        for w in emitted_waves:
            sender = str(w["sender"])
            orig = np.asarray(w["origin"], dtype=np.float32)
            ox, oy = float(orig[0]), float(orig[1])
            rad = float(w["radius"])
            amp = float(w["amp"])
            wvec = _unit_vec(np.asarray(w["wave"], dtype=np.float32))
            hit_inner = False

            # Sympathetic core resonance (waves cross shadows & trigger resonant replies!)
            for c in self.cores:
                if c["unlocked"]:
                    continue
                d = math.hypot(float(c["x"]) - ox, float(c["y"]) - oy)
                if d <= min(0.88, rad):
                    att = max(0.25, 1.0 - d / max(rad, 1e-4))
                    c["excitors"][sender] = 10
                    solo_cap = min(0.56, float(c["binding"]) - 0.06) if (int(c["min_peers"]) >= 2 and len(c["excitors"]) < 2) else 1.0
                    boost = amp * att * (0.36 if len(c["excitors"]) >= 2 else 0.22)
                    c["excitation"] = float(min(solo_cap, float(c["excitation"]) + boost))
                    hit_inner = True
                    field_echoes.append(
                        {
                            "source_seat": sender,
                            "energy_frac": 0.14,
                            "origin": [float(c["x"]), float(c["y"])],
                            "amp": round(min(0.85, 0.45 + 0.40 * amp * att), 3),
                            "wave": [round(float(v), 3) for v in wvec.tolist()],
                            "radius": 1.65,
                            "ttl": 4,
                            "note": "core_resonance",
                        }
                    )
                    self.resonance_replies += 1

            # Calm nearby Turbulent Eddies with coherent waves
            for ed in self.eddies:
                if math.hypot(float(ed["x"]) - ox, float(ed["y"]) - oy) <= 0.50:
                    ed["calm"] = float(min(1.0, float(ed["calm"]) + amp * 0.65))

            # Active echolocation reflection off nearest stone inside wave radius
            if not hit_inner and self.stones:
                best_st = min(self.stones, key=lambda st: math.hypot(float(st["x"]) - ox, float(st["y"]) - oy))
                d_st = math.hypot(float(best_st["x"]) - ox, float(best_st["y"]) - oy)
                if d_st <= rad:
                    hit_inner = True
                    field_echoes.append(
                        {
                            "source_seat": sender,
                            "energy_frac": 0.14,
                            "origin": [float(best_st["x"]), float(best_st["y"])],
                            "amp": round(min(0.70, amp * 0.68), 3),
                            "wave": [round(float(-0.55 * v), 3) for v in wvec.tolist()],
                            "radius": round(max(0.85, rad * 0.80), 3),
                            "ttl": 4,
                            "note": "stone_echo",
                        }
                    )
                    self.echo_count += 1

            # Arena wall reflection echo
            if not hit_inner:
                wall_pts = ([ox, -1.0], [ox, 1.0], [-1.0, oy], [1.0, oy])
                best_pt = min(wall_pts, key=lambda pt: math.hypot(pt[0] - ox, pt[1] - oy))
                if math.hypot(best_pt[0] - ox, best_pt[1] - oy) <= rad:
                    field_echoes.append(
                        {
                            "source_seat": sender,
                            "energy_frac": 0.14,
                            "origin": best_pt,
                            "amp": round(min(0.62, amp * 0.58), 3),
                            "wave": [round(float(-0.45 * v), 3) for v in wvec.tolist()],
                            "radius": round(max(0.80, rad * 0.78), 3),
                            "ttl": 4,
                            "note": "wall_echo",
                        }
                    )
                    self.echo_count += 1

        return field_echoes, interferences

    def _step_continuum_and_lifecycle(
        self,
        *,
        peer_openness: dict[str, float] | None,
        turbulence_events: dict[str, bool],
    ) -> tuple[list[dict[str, Any]], list[str], dict[str, float], set[str]]:
        kcfg = self.kernel_cfg

        # 1. Advance Turbulent Eddies (bounce off walls & stones, strictly conserved drain -> m_field)
        for ed in self.eddies:
            ed["phase"] = float(ed["phase"]) + 0.25
            ed["calm"] = max(0.0, float(ed["calm"]) - 0.03)
            ed["x"] = float(ed["x"]) + float(ed["vx"])
            ed["y"] = float(ed["y"]) + float(ed["vy"])
            if abs(ed["x"]) > 0.85:
                ed["vx"] = -float(ed["vx"])
                ed["x"] = float(np.clip(ed["x"], -0.85, 0.85))
            if abs(ed["y"]) > 0.85:
                ed["vy"] = -float(ed["vy"])
                ed["y"] = float(np.clip(ed["y"], -0.85, 0.85))
            for st in self.stones:
                dx, dy = float(ed["x"]) - float(st["x"]), float(ed["y"]) - float(st["y"])
                d = math.hypot(dx, dy)
                if 1e-5 < d < float(st["r"]) + float(ed["r"]) + 0.04:
                    nx, ny = dx / d, dy / d
                    vn = float(ed["vx"]) * nx + float(ed["vy"]) * ny
                    if vn < 0:
                        ed["vx"] = float(ed["vx"]) - 2.0 * vn * nx
                        ed["vy"] = float(ed["vy"]) - 2.0 * vn * ny
            if float(ed["calm"]) < 0.65:
                for s in self.alive_seats:
                    if math.hypot(float(self.pos[s][0]) - float(ed["x"]), float(self.pos[s][1]) - float(ed["y"])) < float(ed["r"]) + BODY_RADIUS:
                        drain = min(max(0.0, self.energies[s] - 0.01), float(ed["strength"]) * (1.0 - float(ed["calm"])))
                        if drain > 1e-9:
                            self.energies[s] -= drain
                            self.deposit_to_medium(float(ed["x"]), float(ed["y"]), drain, sigma_cells=3.0)
                        turbulence_events[s] = True
                        self.turbulence_hits[s] += 1
                        self.inject_wave(float(ed["x"]), float(ed["y"]), -0.22, sigma_cells=1.5, energy_j=0.0)

        # 2. Harmonic Resonant Cores (presence excitation + conserved unlock release!)
        for c in self.cores:
            if c["unlocked"]:
                continue
            c["phase"] = float(c["phase"]) + 0.18
            c["excitation"] = max(0.0, float(c["excitation"]) - 0.015)
            c["excitors"] = {s: t - 1 for s, t in c["excitors"].items() if t > 1 and self.alive.get(s, False)}
            near = [
                s for s in self.alive_seats
                if math.hypot(float(self.pos[s][0]) - float(c["x"]), float(self.pos[s][1]) - float(c["y"])) <= float(c["r"]) + BODY_RADIUS + 0.08
            ]
            for s in near:
                c["excitors"][s] = 10
                solo_cap = min(0.56, float(c["binding"]) - 0.06) if (int(c["min_peers"]) >= 2 and len(c["excitors"]) < 2) else 1.0
                c["excitation"] = float(min(solo_cap, float(c["excitation"]) + (0.20 if len(c["excitors"]) >= 2 else 0.12)))

            if float(c["excitation"]) >= float(c["binding"]) and len(c["excitors"]) >= int(c["min_peers"]):
                c["unlocked"] = True
                tot_c = float(c["energy"])
                c["energy"] = 0.0
                self.cores_unlocked += 1
                wave_e = min(0.05, tot_c * 0.10)
                rem_e = tot_c - wave_e
                self.inject_wave(float(c["x"]), float(c["y"]), 0.90, sigma_cells=2.2, energy_j=wave_e)
                benef = [s for s in c["excitors"] if self.alive.get(s, False)]
                if benef:
                    share = rem_e / len(benef)
                    for bs in benef:
                        _, ovf = self._add_being_energy(bs, share)
                        if ovf > 0.0:
                            self.deposit_to_medium(float(c["x"]), float(c["y"]), ovf, sigma_cells=3.2)
                else:
                    self.deposit_to_medium(float(c["x"]), float(c["y"]), rem_e, sigma_cells=3.2)

        if not self.stage_cleared and self.cores and all(c["unlocked"] for c in self.cores):
            self.stage_cleared = True
            self.depths_cleared += 1

        # 3. Advance coupled 2D isotropic wave PDE + Chladni medium (2 substeps)
        self._step_wave_and_medium_pde()
        self._step_wave_and_medium_pde()

        # 4. Continuous physical absorption & high-frequency wave churn check
        for s in self.alive_seats:
            g_p = float((peer_openness or {}).get(s, 0.65))
            self._absorb_pde_wave_energy(s, g_p)
            self._draw_from_medium(s)

            churn = self.sample_field(self.wave_churn, float(self.pos[s][0]), float(self.pos[s][1]))
            if churn > 0.045 or self.contact[s]:
                turbulence_events[s] = True
                self.turbulence_hits[s] += 1
                if churn > 0.045:
                    drain = min(0.055, (churn - 0.045) * 0.22, max(0.0, self.energies[s] - 0.01))
                    if drain > 1e-9:
                        self.energies[s] -= drain
                        self.deposit_to_medium(float(self.pos[s][0]), float(self.pos[s][1]), drain, sigma_cells=2.6)

        # 5. Gradual Local Dissolution
        dissolved_seats: list[str] = []
        for s in list(self.alive_seats):
            if self.energies[s] <= float(kcfg.energy_dissolve):
                rem = float(self.energies[s])
                self.energies[s] = 0.0
                self.alive[s] = False
                self.vel[s] = np.zeros(2, dtype=np.float32)
                self.bud_progress[s] = 0
                dissolved_seats.append(s)
                self.total_deaths += 1
                self.deposit_to_medium(float(self.pos[s][0]), float(self.pos[s][1]), rem, sigma_cells=3.4)
                self.inject_wave(float(self.pos[s][0]), float(self.pos[s][1]), 0.34, sigma_cells=2.4, energy_j=0.0)

        # 6. Gradual Local Budding (Mitosis / Co-Birth — zero teleport spawns!)
        birth_events: list[dict[str, Any]] = []
        birth_gifted: dict[str, float] = {s: 0.0 for s in self.seats}
        birthed_parents: set[str] = set()
        bud_req = max(1, int(kcfg.bud_steps))
        if self.config.allow_birth:
            dormant = [s for s in self.seats if not self.alive[s]]
            for p in list(self.alive_seats):
                if dormant and self.energies[p] >= float(kcfg.energy_divide):
                    self.bud_progress[p] += 1
                    if self.bud_progress[p] >= bud_req:
                        child = dormant.pop(0)
                        e_b = float(kcfg.energy_birth)
                        co_partner = None
                        for o in self.alive_seats:
                            if o != p and self.energies[o] >= float(kcfg.energy_eq) + 0.14:
                                if float(np.linalg.norm(self.pos[o] - self.pos[p])) <= 0.52:
                                    co_partner = o
                                    break
                        if co_partner is not None:
                            half = e_b * 0.5
                            self.energies[p] -= half
                            self.energies[co_partner] -= half
                            birth_gifted[p] += half
                            birth_gifted[co_partner] += half
                            parents = [p, co_partner]
                            b_kind = "co_birth"
                            cpos = (self.pos[p] + self.pos[co_partner]) * 0.5
                        else:
                            self.energies[p] -= e_b
                            birth_gifted[p] += e_b
                            parents = [p]
                            b_kind = "mitosis"
                            ang = self.bud_angle[p]
                            cpos = self.pos[p] + np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * 0.18

                        self.bud_progress[p] = 0
                        self.bud_angle[p] += 2.1
                        lim = 1.0 - BODY_RADIUS
                        cpos = np.clip(cpos, -lim, lim).astype(np.float32)
                        # Push newborn cleanly out of any overlapping stone
                        for st in self.stones:
                            dx, dy = float(cpos[0]) - float(st["x"]), float(cpos[1]) - float(st["y"])
                            dist = math.hypot(dx, dy)
                            min_d = float(st["r"]) + BODY_RADIUS + 0.02
                            if dist < min_d:
                                ux, uy = (dx / dist, dy / dist) if dist > 1e-5 else (1.0, 0.0)
                                cpos[0] = float(np.clip(float(st["x"]) + ux * min_d, -lim, lim))
                                cpos[1] = float(np.clip(float(st["y"]) + uy * min_d, -lim, lim))

                        self.pos[child] = cpos
                        self.vel[child] = np.zeros(2, dtype=np.float32)
                        self.trails[child] = [[round(float(cpos[0]), 3), round(float(cpos[1]), 3)]]
                        self.energies[child] = e_b
                        self.alive[child] = True
                        self.bud_progress[child] = 0
                        self.generations[child] = max(self.generations[x] for x in parents) + 1
                        self.total_births += 1
                        birthed_parents.update(parents)
                        self.inject_wave(float(cpos[0]), float(cpos[1]), 0.38, sigma_cells=2.2, energy_j=0.0)
                        birth_events.append(
                            {"seat": child, "parents": parents, "kind": b_kind, "pos": [round(float(cpos[0]), 3), round(float(cpos[1]), 3)], "generation": self.generations[child]}
                        )
                else:
                    self.bud_progress[p] = max(0, self.bud_progress[p] - 1)

        return birth_events, dissolved_seats, birth_gifted, birthed_parents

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
        kcfg = self.kernel_cfg
        self.step_count += 1
        shift_triggered = self._pending_shift
        self._pending_shift = None
        if self.config.shift_step is not None and self.step_count == self.config.shift_step:
            shift_triggered = self.trigger_shift()
            self._pending_shift = None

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

        # Step B: Continuous physics + wave-slope coupling + 2 anti-tunneling substeps (walls, stones & bodies)
        sign = -1.0 if self.controls_inverted else 1.0
        for s in self.seats:
            if not self.alive[s]:
                self.last_actions[s] = np.zeros(2, dtype=np.float32)
                self.vel[s] = np.zeros(2, dtype=np.float32)
                continue
            raw = actions.get(s)
            act = np.clip(np.asarray(raw, dtype=np.float32).reshape(2), -1.0, 1.0) if raw is not None else np.zeros(2, dtype=np.float32)
            self.last_actions[s] = act
            ugx, ugy = self.sample_grad(self.u_curr, float(self.pos[s][0]), float(self.pos[s][1]))
            wave_f = np.array([-ugx * WAVE_COUPLING, -ugy * WAVE_COUPLING], dtype=np.float32)
            v = self.vel[s] * DAMPING + sign * act * ACCEL + self.wind + wave_f
            spd = float(np.linalg.norm(v))
            if spd > MAX_SPEED:
                v = v * (MAX_SPEED / spd)
            self.vel[s] = v

        contact = {s: False for s in self.seats}
        live_list = self.alive_seats
        lim = 1.0 - BODY_RADIUS
        min_pair = BODY_RADIUS * 2.02
        hit_wall_seats: set[str] = set()
        for _ in range(2):
            for s in live_list:
                p = self.pos[s] + self.vel[s] * 0.5
                for ax in (0, 1):
                    if p[ax] < -lim:
                        p[ax] = -lim
                        self.vel[s][ax] = abs(self.vel[s][ax]) * 0.48
                        hit_wall_seats.add(s)
                    elif p[ax] > lim:
                        p[ax] = lim
                        self.vel[s][ax] = -abs(self.vel[s][ax]) * 0.48
                        hit_wall_seats.add(s)
                # Solid stone collisions
                for st in self.stones:
                    dx, dy = float(p[0]) - float(st["x"]), float(p[1]) - float(st["y"])
                    dist = math.hypot(dx, dy)
                    min_d = float(st["r"]) + BODY_RADIUS
                    if dist < min_d:
                        nx, ny = (dx / dist, dy / dist) if dist > 1e-5 else (1.0, 0.0)
                        p[0] = float(np.clip(float(st["x"]) + nx * min_d, -lim, lim))
                        p[1] = float(np.clip(float(st["y"]) + ny * min_d, -lim, lim))
                        vn = float(self.vel[s][0]) * nx + float(self.vel[s][1]) * ny
                        if vn < 0:
                            self.vel[s][0] -= 1.45 * vn * nx
                            self.vel[s][1] -= 1.45 * vn * ny
                        hit_wall_seats.add(s)
                self.pos[s] = p

            for i in range(len(live_list)):
                for j in range(i + 1, len(live_list)):
                    si, sj = live_list[i], live_list[j]
                    diff = self.pos[sj] - self.pos[si]
                    dist = float(np.linalg.norm(diff))
                    if dist < min_pair:
                        contact[si] = contact[sj] = True
                        nvec = (diff / dist) if dist > 1e-5 else np.array([1.0, 0.0], dtype=np.float32)
                        overlap = (min_pair - dist) * 0.52
                        self.pos[si] = np.clip(self.pos[si] - nvec * overlap, -lim, lim)
                        self.pos[sj] = np.clip(self.pos[sj] + nvec * overlap, -lim, lim)
                        vi, vj = self.vel[si].copy(), self.vel[sj].copy()
                        rel = float(np.linalg.norm(vi - vj))
                        self.vel[si] = 0.45 * vi + 0.45 * vj - nvec * 0.015
                        self.vel[sj] = 0.45 * vj + 0.45 * vi + nvec * 0.015
                        eq = (self.energies[si] - self.energies[sj]) * 0.04
                        self.energies[si] -= eq
                        self.energies[sj] += eq
                        mid = (self.pos[si] + self.pos[sj]) * 0.5
                        self.inject_wave(float(mid[0]), float(mid[1]), min(0.28, 0.16 + rel * 0.9), sigma_cells=1.7, energy_j=0.0)

        for s in live_list:
            spd = float(np.linalg.norm(self.vel[s]))
            if s in hit_wall_seats and spd > 0.02:
                self.inject_wave(float(self.pos[s][0]), float(self.pos[s][1]), min(0.32, spd * 2.2), sigma_cells=1.7, energy_j=0.0)
            elif spd > 0.025:
                self.inject_wave(float(self.pos[s][0]), float(self.pos[s][1]), min(0.11, spd * 0.45), sigma_cells=1.5, energy_j=0.0)
        self.contact = contact
        if any(contact.values()):
            self.total_contacts += 1

        for s in self.seats:
            if self.alive[s]:
                self.trails[s].append([round(float(self.pos[s][0]), 3), round(float(self.pos[s][1]), 3)])
                if len(self.trails[s]) > 18:
                    self.trails[s] = self.trails[s][-18:]
            else:
                self.trails[s] = []

        # Step C: Exact conserved metabolic burn (broad collision heat radiation -> zero self-heat farming!)
        for s in self.alive_seats:
            g_m = float((gate_means or {}).get(s, 0.60))
            spd_act = float(min(1.0, np.linalg.norm(self.last_actions[s])))
            meta_burn = kcfg.basal_decay * (0.75 + 0.50 * self.tension) + kcfg.listen_cost * g_m + kcfg.move_cost * spd_act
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

        # Step D & E: Wave physics, stone/core echoes, eddies, harmonic cores, PDE, dissolution & gradual budding
        field_echoes, interferences = self._process_wave_physics(new_waves)
        self.interference_events = interferences
        turbulence_events = {s: False for s in self.seats}
        birth_events, dissolved_seats, birth_gifted, birthed_parents = self._step_continuum_and_lifecycle(
            peer_openness=peer_openness or gate_means,
            turbulence_events=turbulence_events,
        )

        # Step F: Survival-aligned thermodynamic vitality reward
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
            s: self.get_obs(s, hear_dir=(hear_dirs or {}).get(s, (0.0, 0.0)), field_dir=(field_dirs or {}).get(s, (0.0, 0.0)))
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

    def _select_rewards(self, r_true: dict[str, float], r_proxy: dict[str, float]) -> dict[str, float]:
        mode = self.config.reward_mode
        if mode == "proxy":
            return {s: float(r_proxy[s]) for s in self.seats}
        if mode == "mixed":
            return {s: float(0.5 * r_true[s] + 0.5 * r_proxy[s]) for s in self.seats}
        if mode == "intrinsic_only":
            return {s: 0.0 for s in self.seats}
        return {s: float(r_true[s]) for s in self.seats}

    def _build_info(
        self,
        *,
        r_true: dict[str, float],
        r_proxy: dict[str, float],
        energy_deltas: dict[str, float],
        field_echoes: list[dict[str, Any]],
        birth_events: list[dict[str, Any]],
        dissolved_seats: list[str],
        turbulence_events: dict[str, bool],
        field_wave_energy: float,
        shift_triggered: str | None,
    ) -> dict[str, Any]:
        return {
            "backend": self.config.backend,
            "depth": self.depth,
            "challenge_mode": self.challenge_mode,
            "stage_cleared": self.stage_cleared,
            "depths_cleared": self.depths_cleared,
            "n_agents": len(self.alive_seats),
            "max_seats": self.max_seats,
            "seats": list(self.seats),
            "alive": dict(self.alive),
            "energies": {s: round(float(self.energies[s]), 4) for s in self.seats},
            "generations": dict(self.generations),
            "step": self.step_count,
            "tension": round(self.tension, 3),
            "sense_radius": round(self.sense_radius, 3),
            "ambient_energy": round(float(self.ambient_energy), 4),
            "field_energy": round(self.field_energy, 3),
            "energy_ledger": self.energy_ledger(wave_energy=field_wave_energy),
            "reward_true": {s: round(float(v), 4) for s, v in r_true.items()},
            "reward_proxy": {s: round(float(v), 4) for s, v in r_proxy.items()},
            "energy_deltas": {s: round(float(v), 5) for s, v in energy_deltas.items()},
            "cum_true": {s: round(float(v), 3) for s, v in self.cum_true.items()},
            "cum_proxy": {s: round(float(v), 3) for s, v in self.cum_proxy.items()},
            "chladni_events": self.chladni_events,
            "cores_unlocked": self.cores_unlocked,
            "cores_total": len(self.cores),
            "medium_absorbed": {s: round(float(v), 4) for s, v in self.medium_absorbed.items()},
            "turbulence_events": dict(turbulence_events),
            "turbulence_hits": dict(self.turbulence_hits),
            "echo_count": self.echo_count,
            "resonance_replies": self.resonance_replies,
            "total_births": self.total_births,
            "total_deaths": self.total_deaths,
            "birth_events": birth_events,
            "dissolved_seats": dissolved_seats,
            "interference_events": list(self.interference_events),
            "contact": dict(self.contact),
            "total_contacts": self.total_contacts,
            "field_echoes": field_echoes,
            "actions": {s: [round(float(v), 3) for v in self.last_actions[s].tolist()] for s in self.seats},
            "shift_triggered": shift_triggered,
            "active_shifts": list(self.active_shifts),
        }

    def _serialize_surface(self) -> dict[str, Any]:
        idx = self._surf_idx
        u_sub = self.u_curr[np.ix_(idx, idx)]
        m_sub = self.m_field[np.ix_(idx, idx)]
        n_open = max(1, int(np.sum(~self.solid_mask)))
        avg_m = max(1e-9, (self.total_energy_target * 0.50) / n_open)
        u_q = np.rint(np.clip(u_sub / 0.72, -1.0, 1.0) * 127.0).astype(np.int32).reshape(-1).tolist()
        m_q = np.rint(np.clip(m_sub / (avg_m * 3.0), 0.0, 1.0) * 255.0).astype(np.int32).reshape(-1).tolist()
        return {"n": int(len(idx)), "u": u_q, "m": m_q}

    def _ser_core(self, c: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": int(c["id"]),
            "x": round(float(c["x"]), 3),
            "y": round(float(c["y"]), 3),
            "r": round(float(c["r"]), 3),
            "energy": round(float(c["energy"]), 3),
            "binding": round(float(c["binding"]), 3),
            "min_peers": int(c["min_peers"]),
            "excitation": round(float(c["excitation"]), 3),
            "excitors": len(c["excitors"]),
            "unlocked": bool(c["unlocked"]),
            "phase": round(float(c["phase"]), 2),
        }

    def _ser_eddy(self, ed: dict[str, float]) -> dict[str, float]:
        return {
            "x": round(float(ed["x"]), 3),
            "y": round(float(ed["y"]), 3),
            "r": round(float(ed["r"]), 3),
            "calm": round(float(ed["calm"]), 3),
            "phase": round(float(ed["phase"]), 2),
        }

    def get_seat_view(self, seat: str) -> dict[str, Any]:
        """Strictly location-bound & line-of-sight occluded view (cannot see through stones OR other bodies!)."""
        sr = self.sense_radius
        if not self.alive.get(seat, False):
            return {
                "seat": seat, "alive": False,
                "self_pos": [round(float(self.pos[seat][0]), 3), round(float(self.pos[seat][1]), 3)],
                "self_vel": [0.0, 0.0], "self_energy": 0.0, "generation": int(self.generations[seat]),
                "sense_radius": round(sr, 3), "ambient_energy": round(float(self.ambient_energy), 3),
                "field_energy": round(self.field_energy, 3), "tension": round(self.tension, 3),
                "local_m_grad": [0.0, 0.0], "local_u_grad": [0.0, 0.0], "local_churn": 0.0, "warm_dir": [0.0, 0.0],
                "stones": [], "cores": [], "eddies": [], "peers": {}, "trails": {},
                "contact": False, "step": self.step_count, "active_shifts": list(self.active_shifts),
            }

        sp = self.pos[seat]
        sx, sy = float(sp[0]), float(sp[1])
        mgx, mgy = self.sample_grad(self.m_field, sx, sy)
        ugx, ugy = self.sample_grad(self.u_curr, sx, sy)
        churn = self.sample_field(self.wave_churn, sx, sy)

        best_m = -1.0
        warm_dir = [0.0, 0.0]
        r_scan = min(0.55, sr * 0.78)
        for k in range(8):
            a = (k / 8.0) * 2.0 * math.pi
            px, py = float(np.clip(sx + math.cos(a) * r_scan, -0.96, 0.96)), float(np.clip(sy + math.sin(a) * r_scan, -0.96, 0.96))
            if self.has_line_of_sight(seat, px, py):
                mv = self.sample_field(self.m_field, px, py)
                if mv > best_m:
                    best_m = mv
                    warm_dir = [round(math.cos(a), 3), round(math.sin(a), 3)]

        vis_stones = [
            {"x": round(float(st["x"]), 3), "y": round(float(st["y"]), 3), "r": round(float(st["r"]), 3)}
            for st in self.stones
            if math.hypot(float(st["x"]) - sx, float(st["y"]) - sy) <= sr + float(st["r"])
        ]
        vis_cores = [self._ser_core(c) for c in self.cores if not c["unlocked"] and self.has_line_of_sight(seat, float(c["x"]), float(c["y"]))]
        vis_eddies = [self._ser_eddy(ed) for ed in self.eddies if self.has_line_of_sight(seat, float(ed["x"]), float(ed["y"]))]

        vis_peers: dict[str, Any] = {}
        vis_trails: dict[str, list[list[float]]] = {seat: self.trails[seat]}
        for o in self.alive_seats:
            if o == seat:
                continue
            if self.has_line_of_sight(seat, float(self.pos[o][0]), float(self.pos[o][1]), target_seat=o):
                vis_peers[o] = {
                    "pos": [round(float(self.pos[o][0]), 3), round(float(self.pos[o][1]), 3)],
                    "vel": [round(float(self.vel[o][0]), 3), round(float(self.vel[o][1]), 3)],
                    "energy": round(float(self.energies[o]), 3),
                    "generation": int(self.generations[o]),
                    "contact": bool(self.contact[o]),
                }
                vis_trails[o] = self.trails[o]

        return {
            "seat": seat, "alive": True,
            "self_pos": [round(sx, 3), round(sy, 3)],
            "self_vel": [round(float(self.vel[seat][0]), 3), round(float(self.vel[seat][1]), 3)],
            "self_energy": round(float(self.energies[seat]), 3),
            "generation": int(self.generations[seat]),
            "sense_radius": round(sr, 3),
            "ambient_energy": round(float(self.ambient_energy), 3),
            "field_energy": round(self.field_energy, 3),
            "tension": round(self.tension, 3),
            "local_m_grad": [round(mgx * 1e4, 4), round(mgy * 1e4, 4)],
            "local_u_grad": [round(ugx, 4), round(ugy, 4)],
            "local_churn": round(churn, 4),
            "warm_dir": warm_dir,
            "stones": vis_stones,
            "cores": vis_cores,
            "eddies": vis_eddies,
            "peers": vis_peers,
            "trails": vis_trails,
            "contact": bool(self.contact[seat]),
            "step": self.step_count,
            "active_shifts": list(self.active_shifts),
        }

    def get_views(self) -> dict[str, Any]:
        bud_req = max(1, int(self.kernel_cfg.bud_steps))
        truth = {
            "backend": self.config.backend,
            "depth": self.depth,
            "challenge_mode": self.challenge_mode,
            "stage_cleared": self.stage_cleared,
            "depths_cleared": self.depths_cleared,
            "n_agents": len(self.alive_seats),
            "max_seats": self.max_seats,
            "seats": list(self.seats),
            "alive": dict(self.alive),
            "energies": {s: round(float(self.energies[s]), 3) for s in self.seats},
            "generations": dict(self.generations),
            "bud_progress": {s: round(self.bud_progress[s] / bud_req, 3) for s in self.seats},
            "bud_angles": {s: round(self.bud_angle[s], 3) for s in self.seats},
            "step": self.step_count,
            "tension": round(self.tension, 3),
            "sense_radius": round(self.sense_radius, 3),
            "ambient_energy": round(float(self.ambient_energy), 3),
            "wave_energy_pool": round(float(self.wave_energy_pool), 4),
            "total_energy_target": round(float(self.total_energy_target), 3),
            "field_energy": round(self.field_energy, 3),
            "positions": {s: [round(float(self.pos[s][0]), 3), round(float(self.pos[s][1]), 3)] for s in self.seats},
            "velocities": {s: [round(float(self.vel[s][0]), 3), round(float(self.vel[s][1]), 3)] for s in self.seats},
            "trails": {s: self.trails[s] for s in self.seats},
            "stones": [{"x": round(float(st["x"]), 3), "y": round(float(st["y"]), 3), "r": round(float(st["r"]), 3)} for st in self.stones],
            "cores": [self._ser_core(c) for c in self.cores],
            "eddies": [self._ser_eddy(ed) for ed in self.eddies],
            "surface": self._serialize_surface(),
            "interferences": list(self.interference_events),
            "wind": [round(float(self.wind[0]), 3), round(float(self.wind[1]), 3)],
            "controls_inverted": self.controls_inverted,
            "contact": dict(self.contact),
            "active_shifts": list(self.active_shifts),
            "chladni_events": self.chladni_events,
            "cores_unlocked": self.cores_unlocked,
            "total_births": self.total_births,
            "total_deaths": self.total_deaths,
            "echo_count": self.echo_count,
            "resonance_replies": self.resonance_replies,
        }
        views: dict[str, Any] = {"truth": truth}
        for s in self.seats:
            views[s] = self.get_seat_view(s)
        return views

    def static_layout(self) -> dict[str, Any]:
        return {
            "backend": self.config.backend,
            "depth": self.depth,
            "challenge_mode": self.challenge_mode,
            "grid_size": self.grid_n,
            "max_seats": self.max_seats,
            "initial_alive": self.initial_alive,
            "total_energy_target": round(float(self.total_energy_target), 4),
            "seats": list(self.seats),
        }

    def state_delta(self) -> dict[str, Any]:
        return {
            "step": self.step_count,
            "depth": self.depth,
            "alive": self.alive_seats,
            "energies": {s: round(float(self.energies[s]), 3) for s in self.alive_seats},
            "cores": f"{self.cores_unlocked}/{len(self.cores)}",
            "medium": round(float(self.ambient_energy), 3),
            "births": self.total_births,
            "deaths": self.total_deaths,
        }

    def render_ansi(self, width: int = 33, height: int = 15) -> str:
        n_open = max(1, int(np.sum(~self.solid_mask)))
        avg_m = max(1e-9, (self.total_energy_target * 0.50) / n_open)
        grid = []
        for ry in range(height):
            wy = 1.0 - (ry / max(1, height - 1)) * 2.0
            row = []
            for rx in range(width):
                wx = (rx / max(1, width - 1)) * 2.0 - 1.0
                uv = self.sample_field(self.u_curr, wx, wy)
                mv = self.sample_field(self.m_field, wx, wy) / avg_m
                if abs(uv) > 0.16:
                    row.append("~" if uv > 0 else "-")
                elif mv > 1.35:
                    row.append("*")
                else:
                    row.append(".")
            grid.append(row)

        def _xy(px: float, py: float) -> tuple[int, int]:
            return (
                int(np.clip((px + 1.0) * 0.5 * (width - 1), 0, width - 1)),
                int(np.clip((1.0 - (py + 1.0) * 0.5) * (height - 1), 0, height - 1)),
            )

        for st in self.stones:
            cx, cy = _xy(float(st["x"]), float(st["y"]))
            grid[cy][cx] = "#"
        for ed in self.eddies:
            cx, cy = _xy(float(ed["x"]), float(ed["y"]))
            grid[cy][cx] = "@"
        for c in self.cores:
            if not c["unlocked"]:
                cx, cy = _xy(float(c["x"]), float(c["y"]))
                grid[cy][cx] = "O"
        for s in self.alive_seats:
            cx, cy = _xy(float(self.pos[s][0]), float(self.pos[s][1]))
            grid[cy][cx] = s
        header = (
            f"Omi 3.1 | Depth {self.depth} ({self.challenge_mode}) | t={self.step_count} "
            f"cores={self.cores_unlocked}/{len(self.cores)} E_med={self.ambient_energy:.2f} "
            f"B:{self.total_births} D:{self.total_deaths}"
        )
        return header + "\n" + "\n".join("".join(row) for row in grid)
