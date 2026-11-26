"""Omi 3.0 ("O") Unified Conserved Wave-Energy Continuum: 2D isotropic wave PDE, conserved Chladni medium & gradual budding."""

from __future__ import annotations

import math
from typing import Any

from gymnasium import spaces
import numpy as np

from config import KernelConfig, WorldConfig

ALL_SEATS = ("A", "B", "C", "D")
BODY_RADIUS = 0.072
DAMPING = 0.74
ACCEL = 0.135
MAX_SPEED = 0.21
WAVE_COUPLING = 0.036  # Physical wave-slope force (-k * grad(u))


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else np.zeros_like(v, dtype=np.float32)


def sense_wave_36d(
    *,
    vel: np.ndarray,
    energy_norm: float,
    contact: bool,
    medium_sec: np.ndarray,
    wave_sec: np.ndarray,
    peer_sec: np.ndarray,
    pos: np.ndarray,
    peer_hear_dir: tuple[float, float],
    field_hear_dir: tuple[float, float],
) -> np.ndarray:
    """Strictly ego-centric, normalized 36-dim continuous wave-medium sensory manifold (zero global coordinate leaks).

    Identical schema across any living count (1..4) and across LivingFieldWorld & MuJoCoFieldWorld:
      - ``[0..1]``  : own normalized velocity ``vel / MAX_SPEED``
      - ``[2]``     : tactile body-contact impulse
      - ``[3]``     : internal vitality ``E_t / E_cap``
      - ``[4..11]`` : 8 radial sectors of local medium warmth contrast ``(m - m_avg)`` strictly within ``sense_radius``
      - ``[12..19]``: 8 radial sectors of local 2D physical wave surface ``u(x,y)`` (feels arriving ripples & reflections!)
      - ``[20..27]``: 8 radial sectors of visible living peer bodies strictly within ``sense_radius``
      - ``[28..31]``: 4 cardinal boundary proximity sensors (-y, +y, -x, +x)
      - ``[32..33]``: incoming peer relational wave gradient ``(peer_dx, peer_dy)``
      - ``[34..35]``: incoming boundary/interference reflection gradient ``(field_dx, field_dy)``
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


# Backwards-friendly alias
sense_radial_36d = sense_wave_36d


class LivingFieldWorld:
    """Omi 3.0 ("O"): strictly conserved coupled 2D isotropic wave PDE + Chladni energy-density continuum.

    Zero discrete object classes (no motes, wells, statics, obstacles, or random teleport spawns):
      - **Step 0:** Real 2D 9-point isotropic physical wave surface ``u(x,y,t)`` with Neumann boundary
        reflections, constructive/destructive superposition, and physical wave-slope coupling ``-k grad(u)``.
      - **Step 1:** Strictly conserved Float64 continuous medium ``m(x,y,t) >= 0`` driven by exact zero-sum
        antisymmetric diffusion + Chladni acoustic gathering toward constructive wave intensity ``I = ema(u^2)``.
        Exact invariant: ``sum(beings) + (wave_energy_pool + field_waves) + sum(m_field) == E_total`` to ``< 1e-12``.
      - **Step 2:** Strict location-bound horizon ``sense_radius``; unseen selves stay behind mist while their
        physical ripples cross the mist and reflect off walls.
      - **Step 3:** Gradual local budding (``bud_progress`` swell before mitosis/co-birth beside parent),
        gradual local dissolution (100% returned softly right where the body rested), and local peak
        condensation (``embody_seat`` drawing exact ``energy_birth`` from the warmest peak of ``m_field``).
    """

    def __init__(self, config: WorldConfig | None = None, kernel_cfg: KernelConfig | None = None) -> None:
        self.config = config or WorldConfig(backend="field")
        self.kernel_cfg = kernel_cfg or KernelConfig()
        self.max_seats = max(2, min(len(ALL_SEATS), max(int(self.config.max_seats), int(self.config.n_agents))))
        self.initial_alive = max(1, min(self.max_seats, int(self.config.n_agents)))
        self.n_agents = self.initial_alive
        self.seats: tuple[str, ...] = ALL_SEATS[: self.max_seats]
        self.max_steps = int(self.config.max_steps)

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
        self.wave_energy_pool: float = 0.0
        self.total_energy_target: float = 0.0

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
        # 0.0 tension -> 1.55 (wide horizon) | 0.45 -> 1.06 (natural local horizon) | 1.0 -> 0.52 (deep mist)
        return 1.55 - 1.03 * self.tension

    @property
    def alive_seats(self) -> list[str]:
        return [s for s in self.seats if self.alive.get(s, False)]

    @property
    def ambient_energy(self) -> float:
        """Total conserved energy currently held across the continuous medium ``m(x,y)``."""
        return float(np.sum(self.m_field))

    @property
    def field_energy(self) -> float:
        return float(np.clip(self.ambient_energy / max(1.0, self.total_energy_target * 0.65), 0.0, 1.0))

    def set_tension(self, val: float) -> None:
        self.config.tension = float(np.clip(val, 0.0, 1.0))

    def total_energy(self, field_wave_energy: float = 0.0) -> float:
        """Exact sum of ALL energy in the universe: beings + waves (2D PDE + SharedField) + medium m(x,y)."""
        e_beings = sum(float(self.energies[s]) for s in self.seats if self.alive[s])
        e_waves = float(self.wave_energy_pool) + float(field_wave_energy)
        e_med = float(np.sum(self.m_field))
        return float(e_beings + e_waves + e_med)

    def energy_ledger(self, wave_energy: float = 0.0) -> dict[str, float]:
        e_b = sum(float(self.energies[s]) for s in self.seats if self.alive[s])
        e_w = float(self.wave_energy_pool) + float(wave_energy)
        e_m = float(np.sum(self.m_field))
        tot = e_b + e_w + e_m
        return {
            "total": round(tot, 6),
            "target": round(self.total_energy_target, 6),
            "error": float(abs(tot - self.total_energy_target)),
            "beings": round(e_b, 4),
            "waves": round(e_w, 4),
            "medium": round(e_m, 4),
            "ambient": round(e_m, 4),
        }

    # ---------- Continuous 2D Field Helpers (Exact Float64 Conservation) ----------

    def _world_to_grid(self, wx: float, wy: float) -> tuple[float, float]:
        gx = (float(wx) + 1.0) * 0.5 * (self.grid_n - 1)
        gy = (float(wy) + 1.0) * 0.5 * (self.grid_n - 1)
        return float(np.clip(gx, 0.0, self.grid_n - 1.0001)), float(np.clip(gy, 0.0, self.grid_n - 1.0001))

    def sample_field(self, buf: np.ndarray, wx: float, wy: float) -> float:
        gx, gy = self._world_to_grid(wx, wy)
        i0 = int(gx)
        j0 = int(gy)
        i1 = min(self.grid_n - 1, i0 + 1)
        j1 = min(self.grid_n - 1, j0 + 1)
        fx = gx - i0
        fy = gy - j0
        v00 = buf[j0, i0]
        v10 = buf[j0, i1]
        v01 = buf[j1, i0]
        v11 = buf[j1, i1]
        return float((v00 * (1.0 - fx) + v10 * fx) * (1.0 - fy) + (v01 * (1.0 - fx) + v11 * fx) * fy)

    def sample_grad(self, buf: np.ndarray, wx: float, wy: float) -> tuple[float, float]:
        step = 2.0 / (self.grid_n - 1)
        dx = (self.sample_field(buf, min(1.0, wx + step), wy) - self.sample_field(buf, max(-1.0, wx - step), wy)) * 0.5
        dy = (self.sample_field(buf, wx, min(1.0, wy + step)) - self.sample_field(buf, wx, max(-1.0, wy - step))) * 0.5
        return float(dx), float(dy)

    def deposit_to_medium(self, wx: float, wy: float, energy: float, sigma_cells: float = 2.4) -> None:
        """Conservatively deposit ``energy`` smoothly into ``m_field`` right around ``(wx, wy)``."""
        en = float(energy)
        if en <= 0.0:
            return
        cx, cy = self._world_to_grid(wx, wy)
        rad = max(2, int(math.ceil(sigma_cells * 3.0)))
        i0 = max(0, int(cx) - rad)
        i1 = min(self.grid_n, int(cx) + rad + 1)
        j0 = max(0, int(cy) - rad)
        j1 = min(self.grid_n, int(cy) + rad + 1)
        dx = self._gx[j0:j1, i0:i1] - cx
        dy = self._gy[j0:j1, i0:i1] - cy
        w = np.exp(-0.5 * (dx * dx + dy * dy) / max(sigma_cells * sigma_cells, 1e-6))
        s = float(np.sum(w))
        if s > 1e-12:
            self.m_field[j0:j1, i0:i1] += w * (en / s)
        else:
            self.m_field += en / self.grid_n2

    def return_to_medium(self, energy: float, origin: tuple[float, float] | list[float] | None = None) -> None:
        """Return dissipated or overflow energy verbatim into ``m_field``."""
        en = float(energy)
        if en <= 0.0:
            return
        if origin is not None:
            self.deposit_to_medium(float(origin[0]), float(origin[1]), en, sigma_cells=3.0)
        else:
            self.m_field += en / self.grid_n2

    def inject_wave(self, wx: float, wy: float, amp: float, sigma_cells: float = 1.85, energy_j: float = 0.0) -> None:
        """Excite a smooth isotropic Gaussian displacement on ``u_curr`` and credit exact ``energy_j`` to ``wave_energy_pool``."""
        cx, cy = self._world_to_grid(wx, wy)
        rad = max(2, int(math.ceil(sigma_cells * 3.0)))
        i0 = max(0, int(cx) - rad)
        i1 = min(self.grid_n, int(cx) + rad + 1)
        j0 = max(0, int(cy) - rad)
        j1 = min(self.grid_n, int(cy) + rad + 1)
        dx = self._gx[j0:j1, i0:i1] - cx
        dy = self._gy[j0:j1, i0:i1] - cy
        g = np.exp(-0.5 * (dx * dx + dy * dy) / max(sigma_cells * sigma_cells, 1e-6))
        self.u_curr[j0:j1, i0:i1] = np.clip(self.u_curr[j0:j1, i0:i1] + float(amp) * g, -3.5, 3.5)
        if energy_j > 0.0:
            self.wave_energy_pool += float(energy_j)

    def draw_exact_from_medium_peak(self, amount: float) -> np.ndarray | None:
        """Locate the warmest interior peak of ``m_field`` and draw exact ``amount`` conservatively around it."""
        need = float(amount)
        if need <= 0.0:
            return np.zeros(2, dtype=np.float32)
        tot = float(np.sum(self.m_field))
        if tot < need + 1e-9:
            return None

        # 3x3 smoothed interior density map (keeps newly condensed being cleanly off walls)
        pad = 3
        m = self.m_field
        smooth = (
            m[1:-1, 1:-1]
            + m[:-2, 1:-1]
            + m[2:, 1:-1]
            + m[1:-1, :-2]
            + m[1:-1, 2:]
            + 0.5 * (m[:-2, :-2] + m[:-2, 2:] + m[2:, :-2] + m[2:, 2:])
        )
        inner = smooth[pad - 1 : self.grid_n - pad - 1, pad - 1 : self.grid_n - pad - 1]
        pj_rel, pi_rel = np.unravel_index(int(np.argmax(inner)), inner.shape)
        pj = int(pj_rel) + pad
        pi = int(pi_rel) + pad
        wx = float(self._wx[pj, pi])
        wy = float(self._wy[pj, pi])

        # Draw locally around the peak first (proportional to Gaussian weight * local density)
        rad = 6
        i0, i1 = max(0, pi - rad), min(self.grid_n, pi + rad + 1)
        j0, j1 = max(0, pj - rad), min(self.grid_n, pj + rad + 1)
        dx = self._gx[j0:j1, i0:i1] - pi
        dy = self._gy[j0:j1, i0:i1] - pj
        w = np.exp(-0.5 * (dx * dx + dy * dy) / 9.0)
        avail_local = self.m_field[j0:j1, i0:i1] * w
        sum_local = float(np.sum(avail_local))
        drawn = 0.0
        if sum_local > 1e-12:
            take_local = min(need, sum_local * 0.92)
            delta = avail_local * (take_local / sum_local)
            delta = np.minimum(delta, self.m_field[j0:j1, i0:i1])
            self.m_field[j0:j1, i0:i1] -= delta
            drawn = float(np.sum(delta))

        rem = need - drawn
        if rem > 1e-12:
            tot_rem = float(np.sum(self.m_field))
            if tot_rem > 1e-12:
                frac = min(1.0, rem / tot_rem)
                self.m_field *= (1.0 - frac)
        return np.array([wx, wy], dtype=np.float32)

    def _add_being_energy(self, seat: str, delta: float) -> tuple[float, float]:
        """Add ``delta`` to ``seat`` strictly capped at ``energy_cap``; returns ``(applied, overflow_to_medium)``."""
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
        """Resonant energy transfer directly from the 2D physical wave surface ``u(x,y)`` into an attentive being."""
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
        """Continuous local absorption of medium warmth right under a living presence (zero pop-in motes!)."""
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
        w = np.exp(-0.5 * (dx * dx + dy * dy) / 3.4)
        avg_m = max(1e-9, (self.total_energy_target * 0.58) / self.grid_n2)
        bg_floor = avg_m * (0.28 + 0.16 * self.tension)
        excess = np.maximum(0.0, self.m_field[j0:j1, i0:i1] - bg_floor)
        # Smooth absorption rate scaled cleanly to local warmth gradient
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
        """Advance coupled 2D isotropic wave PDE + strictly conservative Chladni medium flux by 1 substep."""
        c2 = float(self.config.wave_c2)
        damp = float(self.config.wave_damp)
        refl = float(self.config.wall_refl)
        d_diff = float(self.config.medium_diff)
        g_chladni = float(self.config.chladni_gain)
        u = self.u_curr
        up = self.u_prev
        un = self.u_next

        # 9-point isotropic Laplacian (completely circular wavefronts, zero diamond artifacts)
        lap = (
            0.8 * (u[1:-1, :-2] + u[1:-1, 2:] + u[:-2, 1:-1] + u[2:, 1:-1])
            + 0.2 * (u[:-2, :-2] + u[:-2, 2:] + u[2:, :-2] + u[2:, 2:])
            - 4.0 * u[1:-1, 1:-1]
        )
        un[1:-1, 1:-1] = (2.0 * u[1:-1, 1:-1] - up[1:-1, 1:-1] + c2 * lap) * (1.0 - damp)
        # Smooth reflective Neumann boundaries
        un[0, :] = un[1, :] * refl
        un[-1, :] = un[-2, :] * refl
        un[:, 0] = un[:, 1] * refl
        un[:, -1] = un[:, -2] * refl
        np.clip(un, -4.0, 4.0, out=un)

        # Swap buffers
        self.u_prev, self.u_curr, self.u_next = self.u_curr, self.u_next, self.u_prev

        u2 = self.u_curr * self.u_curr
        du = self.u_curr - self.u_prev
        self.wave_intensity = 0.92 * self.wave_intensity + 0.08 * u2
        self.wave_churn = 0.78 * self.wave_churn + 0.22 * (du * du)

        # Exact damped wave energy returned directly into m_field along active wave surface
        if self.wave_energy_pool > 1e-12:
            u2_tot = float(np.sum(u2))
            if u2_tot < 1e-12:
                self.m_field += self.wave_energy_pool / self.grid_n2
                self.wave_energy_pool = 0.0
            else:
                damped_j = self.wave_energy_pool * (1.0 - (1.0 - damp) ** 2)
                self.wave_energy_pool -= damped_j
                self.m_field += damped_j * (u2 / u2_tot)

        # Pairwise antisymmetric zero-sum conservative flux (Diffusion + Chladni Acoustic Gathering)
        m = self.m_field
        inten = self.wave_intensity

        # Horizontal pairs
        m_l, m_r = m[:, :-1], m[:, 1:]
        i_l, i_r = inten[:, :-1], inten[:, 1:]
        fx = d_diff * (m_l - m_r) + g_chladni * 0.5 * (m_l + m_r) * (i_r - i_l)
        fx = np.clip(fx, -0.22 * m_r, 0.22 * m_l)
        m[:, :-1] -= fx
        m[:, 1:] += fx

        # Vertical pairs
        m_t, m_b = m[:-1, :], m[1:, :]
        i_t, i_b = inten[:-1, :], inten[1:, :]
        fy = d_diff * (m_t - m_b) + g_chladni * 0.5 * (m_t + m_b) * (i_b - i_t)
        fy = np.clip(fy, -0.22 * m_b, 0.22 * m_t)
        m[:-1, :] -= fy
        m[1:, :] += fy

    # ---------- Lifecycle: Local Condensation, Gradual Budding & Dissolution ----------

    def embody_seat(self, seat: str) -> bool:
        """Condense a dormant seat back into embodiment strictly from the warmest peak of ``m_field`` (conserved!)."""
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
        self.medium_absorbed = {s: 0.0 for s in self.seats}
        self.chladni_events = 0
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

        # Total conserved energy scales smoothly with starting population
        self.total_energy_target = float(2.80 + 0.78 * self.initial_alive)

        # Symmetrical calm starting geometry (zero random scatter, gentle natural angular spacing)
        base_angles = [math.pi, 0.0, -math.pi * 0.5, math.pi * 0.5]
        jitter_ang = float(self.rng.uniform(-0.35, 0.35))
        self.pos = {}
        self.vel = {}
        self.trails = {s: [] for s in self.seats}
        self.alive = {s: (i < self.initial_alive) for i, s in enumerate(self.seats)}
        self.energies = {s: (float(self.kernel_cfg.energy_init) if self.alive[s] else 0.0) for s in self.seats}
        self.generations = {s: 0 for s in self.seats}
        self.bud_progress = {s: 0 for s in self.seats}
        self.bud_angle = {s: float(self.rng.uniform(0.0, 2.0 * math.pi)) for s in self.seats}

        for i, s in enumerate(self.seats):
            if self.initial_alive == 2 and i < 2:
                ang = (math.pi if i == 0 else 0.0) + jitter_ang * 0.5
                rad = 0.44
            else:
                ang = base_angles[i % 4] + jitter_ang
                rad = 0.48
            p = np.array([math.cos(ang) * rad, math.sin(ang) * rad], dtype=np.float32)
            self.pos[s] = p
            self.vel[s] = np.zeros(2, dtype=np.float32)
            self.trails[s] = [[round(float(p[0]), 3), round(float(p[1]), 3)]] if self.alive[s] else []

        # Distribute exact remaining conserved energy smoothly into the continuous medium m_field
        # (calm uniform base + 3 gentle organic warm basins so gradients exist immediately from step 0!)
        e_beings = sum(self.energies.values())
        e_med = float(self.total_energy_target - e_beings)
        base_e = e_med * 0.52
        self.m_field.fill(base_e / self.grid_n2)

        basin_e = e_med - base_e
        n_basins = 3
        for k in range(n_basins):
            ang = (2.0 * math.pi * k / n_basins) + float(self.rng.uniform(0.0, 0.9))
            rad = float(self.rng.uniform(0.28, 0.68))
            bx, by = math.cos(ang) * rad, math.sin(ang) * rad
            self.deposit_to_medium(bx, by, basin_e / n_basins, sigma_cells=4.2)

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
            # Conserved turbulent wave burst: transfer small fraction of m_field into counter-phase ripples!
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

    # ---------- Strictly Ego-Centric Local Sensing ----------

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

        avg_m = max(1e-9, (self.total_energy_target * 0.55) / self.grid_n2)
        medium_sec = np.zeros(8, dtype=np.float32)
        wave_sec = np.zeros(8, dtype=np.float32)
        peer_sec = np.zeros(8, dtype=np.float32)

        r_med_near = min(0.28, sr * 0.42)
        r_med_far = min(0.62, sr * 0.85)
        r_wave = 0.20

        for k in range(8):
            ang = ((k + 0.5) / 8.0) * 2.0 * math.pi - math.pi
            ca, sa = math.cos(ang), math.sin(ang)
            # Sample local medium warmth contrast inside horizon (near + mid ring)
            x1 = float(np.clip(sx + ca * r_med_near, -0.98, 0.98))
            y1 = float(np.clip(sy + sa * r_med_near, -0.98, 0.98))
            x2 = float(np.clip(sx + ca * r_med_far, -0.98, 0.98))
            y2 = float(np.clip(sy + sa * r_med_far, -0.98, 0.98))
            m_loc = 0.62 * self.sample_field(self.m_field, x1, y1) + 0.38 * self.sample_field(self.m_field, x2, y2)
            medium_sec[k] = float(math.tanh((m_loc / avg_m - 1.0) * 1.25))

            # Sample physical 2D wave surface u(x,y) on local ring (feels ripples & wall reflections!)
            xw = float(np.clip(sx + ca * r_wave, -0.98, 0.98))
            yw = float(np.clip(sy + sa * r_wave, -0.98, 0.98))
            wave_sec[k] = float(math.tanh(self.sample_field(self.u_curr, xw, yw) * 2.4))

        for o in self.alive_seats:
            if o == seat:
                continue
            dx = float(self.pos[o][0]) - sx
            dy = float(self.pos[o][1]) - sy
            dist = math.hypot(dx, dy)
            if dist <= sr + 1e-4 and dist > 1e-5:
                val = 0.88 * max(0.10, 1.0 - dist / max(sr, 1e-5))
                ang = math.atan2(dy, dx)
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
            peer_hear_dir=hear_dir,
            field_hear_dir=field_dir,
        )

    # ---------- Wave Superposition, Boundary Echoes & Continuous Lifecycle ----------

    def _process_wave_physics(
        self,
        emitted_waves: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Inject emitted waves into 2D PDE, detect constructive interference & boundary reflections (100% conserved!)."""
        field_echoes: list[dict[str, Any]] = []
        interferences: list[dict[str, Any]] = []

        # 1. Constructive / destructive interference between simultaneously emitted peer waves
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
                    # Reinforce constructive standing-wave antinode on the PDE (zero external energy!)
                    self.inject_wave(float(mid[0]), float(mid[1]), 0.35 * strength, sigma_cells=2.0, energy_j=0.0)
                    interferences.append(
                        {
                            "kind": "constructive",
                            "pos": [round(float(mid[0]), 3), round(float(mid[1]), 3)],
                            "strength": round(strength, 3),
                            "seats": [wi["sender"], wj["sender"]],
                        }
                    )
                    field_echoes.append(
                        {
                            "source_seat": wi["sender"],
                            "energy_frac": 0.16,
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
                        {
                            "kind": "destructive",
                            "pos": [round(float(mid[0]), 3), round(float(mid[1]), 3)],
                            "strength": round(strength, 3),
                            "seats": [wi["sender"], wj["sender"]],
                        }
                    )

        # 2. Physical boundary reflections of emitted waves (returns reflected echo on SharedField Slot 2!)
        for w in emitted_waves:
            sender = str(w["sender"])
            orig = np.asarray(w["origin"], dtype=np.float32)
            rad = float(w["radius"])
            amp = float(w["amp"])
            wvec = _unit_vec(np.asarray(w["wave"], dtype=np.float32))
            best_wall_d = 1e9
            wall_pt: list[float] | None = None
            for pt in (
                [float(orig[0]), -1.0],
                [float(orig[0]), 1.0],
                [-1.0, float(orig[1])],
                [1.0, float(orig[1])],
            ):
                d = math.hypot(pt[0] - float(orig[0]), pt[1] - float(orig[1]))
                if d < best_wall_d:
                    best_wall_d = d
                    wall_pt = pt
            if wall_pt is not None and best_wall_d <= rad:
                field_echoes.append(
                    {
                        "source_seat": sender,
                        "energy_frac": 0.14,
                        "origin": wall_pt,
                        "amp": round(min(0.65, amp * 0.62), 3),
                        "wave": [round(float(-0.45 * v), 3) for v in wvec.tolist()],
                        "radius": round(max(0.80, rad * 0.78), 3),
                        "ttl": 4,
                        "note": "wall_echo",
                    }
                )
                self.echo_count += 1

        # 3. Also detect real 2D PDE boundary reflections directly from wall cells when strong ripples arrive!
        if not field_echoes and self.wave_energy_pool > 0.015:
            walls = [
                (float(np.max(np.abs(self.u_curr[0, :]))), int(np.argmax(np.abs(self.u_curr[0, :]))), 0),
                (float(np.max(np.abs(self.u_curr[-1, :]))), int(np.argmax(np.abs(self.u_curr[-1, :]))), self.grid_n - 1),
                (float(np.max(np.abs(self.u_curr[:, 0]))), 0, int(np.argmax(np.abs(self.u_curr[:, 0])))),
                (float(np.max(np.abs(self.u_curr[:, -1]))), self.grid_n - 1, int(np.argmax(np.abs(self.u_curr[:, -1])))),
            ]
            peak_amp, pi, pj = max(walls, key=lambda x: x[0])
            if peak_amp >= 0.14:
                echo_e = min(0.005, self.wave_energy_pool * 0.12)
                self.wave_energy_pool -= echo_e
                wx = float(self._wx[pj, pi])
                wy = float(self._wy[pj, pi])
                field_echoes.append(
                    {
                        "source_seat": None,
                        "energy": echo_e,
                        "origin": [wx, wy],
                        "amp": round(min(0.70, peak_amp * 1.4), 3),
                        "wave": [round(-wx, 3), round(-wy, 3), round(float(math.tanh(self.u_curr[pj, pi] * 2.0)), 3), 0.25],
                        "radius": 1.35,
                        "ttl": 3,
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
        """Run 2 coupled PDE substeps, continuous absorption, turbulent churn check, gradual dissolution & budding."""
        kcfg = self.kernel_cfg

        # 1. Advance coupled 2D isotropic wave PDE + Chladni medium (2 substeps per tick)
        self._step_wave_and_medium_pde()
        self._step_wave_and_medium_pde()

        # 2. Continuous physical absorption (waves + local medium) & turbulent churn dissipation
        for s in self.alive_seats:
            g_p = float((peer_openness or {}).get(s, 0.65))
            self._absorb_pde_wave_energy(s, g_p)
            self._draw_from_medium(s)

            # High-frequency local wave churn or body clash triggers physical turbulence dissipation (100% conserved!)
            churn = self.sample_field(self.wave_churn, float(self.pos[s][0]), float(self.pos[s][1]))
            if churn > 0.045 or self.contact[s]:
                turbulence_events[s] = True
                self.turbulence_hits[s] += 1
                if churn > 0.045:
                    drain = min(0.055, (churn - 0.045) * 0.22, max(0.0, self.energies[s] - 0.01))
                    if drain > 1e-9:
                        self.energies[s] -= drain
                        self.deposit_to_medium(float(self.pos[s][0]), float(self.pos[s][1]), drain, sigma_cells=2.6)

        # 3. Gradual Local Dissolution (100% returned softly right where the being rested!)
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

        # 4. Gradual Local Budding (Mitosis / Co-Birth — ZERO teleport spawns!)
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
                            {
                                "seat": child,
                                "parents": parents,
                                "kind": b_kind,
                                "pos": [round(float(cpos[0]), 3), round(float(cpos[1]), 3)],
                                "generation": self.generations[child],
                            }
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

        # Step B: Continuous physics + physical wave-slope coupling (-k grad(u)) + 2 anti-tunneling collision substeps
        sign = -1.0 if self.controls_inverted else 1.0
        for s in self.seats:
            if not self.alive[s]:
                self.last_actions[s] = np.zeros(2, dtype=np.float32)
                self.vel[s] = np.zeros(2, dtype=np.float32)
                continue
            raw = actions.get(s)
            act = (
                np.clip(np.asarray(raw, dtype=np.float32).reshape(2), -1.0, 1.0)
                if raw is not None
                else np.zeros(2, dtype=np.float32)
            )
            self.last_actions[s] = act
            # Real physical coupling to the 2D wave surface!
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

        # Step C: Exact conserved metabolic burn (being -> medium) & emitted waves (being -> PDE + SharedField)
        # Inelastic collision heat radiates broadly as high-entropy ambient heat so bodies cannot farm collision exhaust!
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
                # 72% enters the physical 2D wave PDE (Chladni gathering!), 28% rides SharedField relational bus!
                pde_e = actual_ew * 0.72
                bus_e = actual_ew - pde_e
                orig = w.get("origin") or self.pos[snd].tolist()
                self.inject_wave(float(orig[0]), float(orig[1]), max(0.28, amp * 0.92), sigma_cells=1.9, energy_j=pde_e)
                w["energy"] = bus_e
            else:
                w["energy"] = 0.0

        # Step D: Wave superposition & boundary reflections
        field_echoes, interferences = self._process_wave_physics(new_waves)
        self.interference_events = interferences

        # Step E: Coupled PDE substeps, continuous absorption, gradual local dissolution & gradual budding
        turbulence_events = {s: False for s in self.seats}
        birth_events, dissolved_seats, birth_gifted, birthed_parents = self._step_continuum_and_lifecycle(
            peer_openness=peer_openness or gate_means,
            turbulence_events=turbulence_events,
        )

        # Step F: Single thermodynamic vitality reward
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
        """Compact 32x32 quantized wave surface u(x,y) + conserved medium density m(x,y) for liquid Studio rendering."""
        idx = self._surf_idx
        u_sub = self.u_curr[np.ix_(idx, idx)]
        m_sub = self.m_field[np.ix_(idx, idx)]
        avg_m = max(1e-9, (self.total_energy_target * 0.55) / self.grid_n2)
        u_q = np.rint(np.clip(u_sub / 0.72, -1.0, 1.0) * 127.0).astype(np.int32).reshape(-1).tolist()
        m_q = np.rint(np.clip(m_sub / (avg_m * 3.0), 0.0, 1.0) * 255.0).astype(np.int32).reshape(-1).tolist()
        return {"n": int(len(idx)), "u": u_q, "m": m_q}

    def get_seat_view(self, seat: str) -> dict[str, Any]:
        """Strictly location-bound perspective for ``seat``: local warmth & wave gradients + peers strictly within ``sense_radius``."""
        sr = self.sense_radius
        if not self.alive.get(seat, False):
            return {
                "seat": seat,
                "alive": False,
                "self_pos": [round(float(self.pos[seat][0]), 3), round(float(self.pos[seat][1]), 3)],
                "self_vel": [0.0, 0.0],
                "self_energy": 0.0,
                "generation": int(self.generations[seat]),
                "sense_radius": round(sr, 3),
                "ambient_energy": round(float(self.ambient_energy), 3),
                "field_energy": round(self.field_energy, 3),
                "tension": round(self.tension, 3),
                "local_m_grad": [0.0, 0.0],
                "local_u_grad": [0.0, 0.0],
                "local_churn": 0.0,
                "warm_dir": [0.0, 0.0],
                "peers": {},
                "trails": {},
                "contact": False,
                "step": self.step_count,
                "active_shifts": list(self.active_shifts),
            }

        sp = self.pos[seat]
        sx, sy = float(sp[0]), float(sp[1])
        mgx, mgy = self.sample_grad(self.m_field, sx, sy)
        ugx, ugy = self.sample_grad(self.u_curr, sx, sy)
        churn = self.sample_field(self.wave_churn, sx, sy)

        # Find warmest visible direction strictly inside sense_radius
        best_m = -1.0
        warm_dir = [0.0, 0.0]
        r_scan = min(0.55, sr * 0.78)
        for k in range(8):
            a = (k / 8.0) * 2.0 * math.pi
            px = float(np.clip(sx + math.cos(a) * r_scan, -0.96, 0.96))
            py = float(np.clip(sy + math.sin(a) * r_scan, -0.96, 0.96))
            mv = self.sample_field(self.m_field, px, py)
            if mv > best_m:
                best_m = mv
                warm_dir = [round(math.cos(a), 3), round(math.sin(a), 3)]

        vis_peers: dict[str, Any] = {}
        vis_trails: dict[str, list[list[float]]] = {seat: self.trails[seat]}
        for o in self.alive_seats:
            if o == seat:
                continue
            if float(np.linalg.norm(self.pos[o] - sp)) <= sr + BODY_RADIUS:
                vis_peers[o] = {
                    "pos": [round(float(self.pos[o][0]), 3), round(float(self.pos[o][1]), 3)],
                    "vel": [round(float(self.vel[o][0]), 3), round(float(self.vel[o][1]), 3)],
                    "energy": round(float(self.energies[o]), 3),
                    "generation": int(self.generations[o]),
                    "contact": bool(self.contact[o]),
                }
                vis_trails[o] = self.trails[o]

        return {
            "seat": seat,
            "alive": True,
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
            "surface": self._serialize_surface(),
            "interferences": list(self.interference_events),
            "wind": [round(float(self.wind[0]), 3), round(float(self.wind[1]), 3)],
            "controls_inverted": self.controls_inverted,
            "contact": dict(self.contact),
            "active_shifts": list(self.active_shifts),
            "chladni_events": self.chladni_events,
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
            "grid_size": self.grid_n,
            "max_seats": self.max_seats,
            "initial_alive": self.initial_alive,
            "total_energy_target": round(float(self.total_energy_target), 4),
            "seats": list(self.seats),
        }

    def state_delta(self) -> dict[str, Any]:
        return {
            "step": self.step_count,
            "alive": self.alive_seats,
            "energies": {s: round(float(self.energies[s]), 3) for s in self.alive_seats},
            "medium": round(float(self.ambient_energy), 3),
            "wave_pool": round(float(self.wave_energy_pool), 4),
            "chladni": self.chladni_events,
            "births": self.total_births,
            "deaths": self.total_deaths,
        }

    def render_ansi(self, width: int = 33, height: int = 15) -> str:
        avg_m = max(1e-9, (self.total_energy_target * 0.55) / self.grid_n2)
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

        for s in self.alive_seats:
            cx = int(np.clip((float(self.pos[s][0]) + 1.0) * 0.5 * (width - 1), 0, width - 1))
            cy = int(np.clip((1.0 - (float(self.pos[s][1]) + 1.0) * 0.5) * (height - 1), 0, height - 1))
            grid[cy][cx] = s
        header = (
            f"Omi 3.0 (O) | t={self.step_count} alive={''.join(self.alive_seats) or '-'} "
            f"E_med={self.ambient_energy:.2f} E_wav={self.wave_energy_pool:.3f} "
            f"births={self.total_births} deaths={self.total_deaths}"
        )
        return header + "\n" + "\n".join("".join(row) for row in grid)
