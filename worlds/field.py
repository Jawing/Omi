"""Omi 2.0 Unified Conserved Spacetime: E_total = const, ONE generalized Form continuum, echolocation & birth/death."""

from __future__ import annotations

import math
from typing import Any

from gymnasium import spaces
import numpy as np

from config import KernelConfig, WorldConfig

ALL_SEATS = ("A", "B", "C", "D")
BODY_RADIUS = 0.095
DAMPING = 0.72
ACCEL = 0.14
MAX_SPEED = 0.22


def _unit_vec(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    return (v / n).astype(np.float32) if n > 1e-6 else np.zeros_like(v, dtype=np.float32)


def form_radius(form: dict[str, Any]) -> float:
    """Continuous physical radius derived solely from energy & binding (zero hardcoded object classes)."""
    e = max(0.0, float(form["energy"]))
    b = float(form["binding"])
    return float(min(0.21, 0.085 + 0.095 * min(1.0, e) + 0.045 * b))


def form_kind_hint(form: dict[str, Any]) -> str:
    """Non-authoritative descriptive label for human UI / diagnostics only (never used by agent sensing!)."""
    if float(form["coherence"]) < 0.0:
        return "turbulent"
    b = float(form["binding"])
    if b >= 0.78:
        return "dense"
    if b >= 0.28:
        return "harmonic"
    return "open"


def sense_radial_36d(
    *,
    pos: np.ndarray,
    vel: np.ndarray,
    energy_norm: float,
    contact: bool,
    sense_radius: float,
    open_pts: list[tuple[np.ndarray, float]],
    bound_pts: list[tuple[np.ndarray, float]],
    peer_pts: list[tuple[np.ndarray, float]],
    dense_forms: list[tuple[float, float, float]],
    peer_hear_dir: tuple[float, float],
    field_hear_dir: tuple[float, float],
) -> np.ndarray:
    """Compute a strictly ego-centric, normalized 36-dim radial sensory manifold (zero global coordinate leaks).

    Identical schema across any living count (1..4) and across LivingFieldWorld & MuJoCoFieldWorld:
      - ``[0..1]``  : own normalized velocity ``vel / MAX_SPEED``
      - ``[2]``     : tactile contact impulse
      - ``[3]``     : internal vitality ``E_t / E_cap``
      - ``[4..11]`` : 8 radial sectors of low-binding & flickering energy density within ``sense_radius``
      - ``[12..19]``: 8 radial sectors of medium-binding harmonic cores (plus faint directional shimmer if excited!)
      - ``[20..27]``: 8 radial sectors of nearby living peer bodies (strictly within ``sense_radius``)
      - ``[28..31]``: 4 cardinal boundary & dense-matter proximity sensors (-y, +y, -x, +x)
      - ``[32..33]``: incoming peer wave gradient ``(peer_dx, peer_dy)``
      - ``[34..35]``: incoming universe echo / harmonic resonance gradient ``(field_dx, field_dy)``
    """
    sx, sy = float(pos[0]), float(pos[1])
    open_sec = np.zeros(8, dtype=np.float32)
    bound_sec = np.zeros(8, dtype=np.float32)
    peer_sec = np.zeros(8, dtype=np.float32)

    def _accum(pts: list[tuple[np.ndarray, float]], target: np.ndarray) -> None:
        for pt, strength in pts:
            dx = float(pt[0]) - sx
            dy = float(pt[1]) - sy
            dist = math.hypot(dx, dy)
            if dist > sense_radius + 1e-4:
                continue
            if dist <= 1e-6:
                if abs(float(strength)) > 1e-6:
                    s_val = float(np.clip(strength, -1.0, 1.0))
                    target[:] = np.clip(target + s_val * 0.5, -1.0, 1.0)
                continue
            val = float(strength) * max(0.08, 1.0 - dist / max(sense_radius, 1e-5))
            ang = math.atan2(dy, dx)
            sec = int(((ang + math.pi) / (2.0 * math.pi)) * 8.0) % 8
            target[sec] = float(np.clip(target[sec] + val, -1.0, 1.0))

    _accum(open_pts, open_sec)
    _accum(bound_pts, bound_sec)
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
    for ox, oy, orad in dense_forms:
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
            [1.0 if contact else 0.0, float(np.clip(energy_norm, 0.0, 1.0))],
            open_sec,
            bound_sec,
            peer_sec,
            np.clip(prox, 0.0, 1.0),
            [float(np.clip(peer_hear_dir[0], -1.0, 1.0)), float(np.clip(peer_hear_dir[1], -1.0, 1.0))],
            [float(np.clip(field_hear_dir[0], -1.0, 1.0)), float(np.clip(field_hear_dir[1], -1.0, 1.0))],
        ]
    ).astype(np.float32)
    assert obs.shape == (36,)
    return np.clip(obs, -1.0, 1.0)


class LivingFieldWorld:
    """Strictly conserved 2D living energy-wave universe (E_total = const, zero hand-crafted object classes).

    All matter exists along ONE continuous ``Form`` spectrum parameterized by ``(energy, binding, coherence, harmonic)``:
      - Low binding + coherent: soft radiant energy clouds absorbable directly.
      - Medium binding + coherent: bound harmonic cores unlocked by sympathetic wave resonance & multi-body coupling.
      - High binding: dense solid reflectors returning active echolocation echoes across the fog.
      - Negative coherence: unstable dissipative eddies scattering noisy echoes & draining vitality.
    Birth (mitosis / co-birth / abiogenesis) and Death (dissolution back into glowing space) strictly preserve ``E_total``.
    """

    def __init__(self, config: WorldConfig | None = None, kernel_cfg: KernelConfig | None = None) -> None:
        self.config = config or WorldConfig(backend="field")
        self.kernel_cfg = kernel_cfg or KernelConfig()
        self.max_seats = max(2, min(len(ALL_SEATS), max(int(self.config.max_seats), int(self.config.n_agents))))
        self.initial_alive = max(1, min(self.max_seats, int(self.config.n_agents)))
        self.n_agents = self.initial_alive
        self.seats: tuple[str, ...] = ALL_SEATS[: self.max_seats]
        self.max_steps = int(self.config.max_steps)

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(36,), dtype=np.float32)

        self.rng = np.random.default_rng(self.config.seed)
        self.pos: dict[str, np.ndarray] = {}
        self.vel: dict[str, np.ndarray] = {}
        self.trails: dict[str, list[list[float]]] = {s: [] for s in self.seats}
        self.alive: dict[str, bool] = {s: False for s in self.seats}
        self.energies: dict[str, float] = {s: 0.0 for s in self.seats}
        self.generations: dict[str, int] = {s: 0 for s in self.seats}

        self.forms: list[dict[str, Any]] = []
        self._next_form_id: int = 1
        self.coherence_anchors: list[dict[str, Any]] = []
        self.interference_events: list[dict[str, Any]] = []
        self.ambient_energy: float = 0.0
        self.total_energy_target: float = 0.0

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
        self.open_absorbs: dict[str, int] = {s: 0 for s in self.seats}
        self.core_unlocks: int = 0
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
        # 0.0 tension -> 1.65 (nearly whole room) | 0.45 -> 1.16 (meaningful local horizon) | 1.0 -> 0.56 (deep mist)
        return 1.65 - 1.09 * self.tension

    @property
    def alive_seats(self) -> list[str]:
        return [s for s in self.seats if self.alive.get(s, False)]

    @property
    def field_energy(self) -> float:
        """Normalized ambient pool fraction in [0, 1] for quick UI/diagnostics compatibility."""
        return float(np.clip(self.ambient_energy / max(1.0, self.total_energy_target * 0.45), 0.0, 1.0))

    def set_tension(self, val: float) -> None:
        self.config.tension = float(np.clip(val, 0.0, 1.0))

    def total_energy(self, wave_energy: float = 0.0) -> float:
        """Exact sum of ALL energy in the universe: beings + forms + waves + ambient."""
        e_beings = sum(float(self.energies[s]) for s in self.seats if self.alive[s])
        e_forms = sum(float(f["energy"]) for f in self.forms)
        return float(e_beings + e_forms + float(wave_energy) + float(self.ambient_energy))

    def energy_ledger(self, wave_energy: float = 0.0) -> dict[str, float]:
        e_b = sum(float(self.energies[s]) for s in self.seats if self.alive[s])
        e_f = sum(float(f["energy"]) for f in self.forms)
        e_w = float(wave_energy)
        e_a = float(self.ambient_energy)
        tot = e_b + e_f + e_w + e_a
        return {
            "total": round(tot, 5),
            "target": round(self.total_energy_target, 5),
            "error": round(abs(tot - self.total_energy_target), 7),
            "beings": round(e_b, 4),
            "forms": round(e_f, 4),
            "waves": round(e_w, 4),
            "ambient": round(e_a, 4),
        }

    def _sample_free(self, avoid: list[tuple[float, float, float]], margin: float = 0.18) -> np.ndarray:
        lim = 1.0 - margin
        for _ in range(80):
            x = float(self.rng.uniform(-lim, lim))
            y = float(self.rng.uniform(-lim, lim))
            if all(math.hypot(x - ax, y - ay) >= d for ax, ay, d in avoid):
                return np.array([x, y], dtype=np.float32)
        return np.array([float(self.rng.uniform(-lim, lim)), float(self.rng.uniform(-lim, lim))], dtype=np.float32)

    def _make_form(
        self,
        *,
        pos: np.ndarray,
        energy: float,
        binding: float,
        coherence: float,
        harmonic: np.ndarray | None = None,
        drift_scale: float = 1.0,
    ) -> dict[str, Any]:
        fid = self._next_form_id
        self._next_form_id += 1
        b = float(np.clip(binding, 0.0, 1.0))
        coh = float(np.clip(coherence, -1.0, 1.0))
        if harmonic is None:
            raw_h = self.rng.normal(0.0, 1.0, size=(4,)).astype(np.float32)
            harm = _unit_vec(raw_h)
        else:
            harm = _unit_vec(np.asarray(harmonic, dtype=np.float32).reshape(4))
        ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
        # High-binding dense stones barely drift; open radiant clouds drift gently
        speed = (0.009 * max(0.0, 1.0 - 1.2 * b)) * drift_scale
        vel = np.array([math.cos(ang) * speed, math.sin(ang) * speed], dtype=np.float32)
        return {
            "id": fid,
            "pos": np.asarray(pos, dtype=np.float32).copy(),
            "vel": vel,
            "energy": max(0.0, float(energy)),
            "binding": b,
            "coherence": coh,
            "harmonic": harm,
            "excitation": 0.0,
            "excitors": {},  # seat -> remaining memory ticks
            "phase": float(self.rng.uniform(0.0, 2.0 * math.pi)),
        }

    def _dense_obstacles(self) -> list[tuple[float, float, float]]:
        return [(float(f["pos"][0]), float(f["pos"][1]), form_radius(f)) for f in self.forms if float(f["binding"]) >= 0.78]

    def _add_being_energy(self, seat: str, delta: float) -> tuple[float, float]:
        """Add ``delta`` to ``seat`` strictly capped at ``energy_cap``; returns ``(applied, overflow_to_ambient)``."""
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

    def embody_seat(self, seat: str) -> bool:
        """Condense a dormant seat back into embodiment strictly out of ``ambient_energy`` (conserved!)."""
        if seat not in self.seats or self.alive.get(seat, False):
            return False
        need = float(self.kernel_cfg.energy_birth)
        if self.ambient_energy < need:
            return False
        avoid = [(float(f["pos"][0]), float(f["pos"][1]), form_radius(f) + 0.16) for f in self.forms if f["binding"] >= 0.78] + [
            (float(self.pos[s][0]), float(self.pos[s][1]), 0.32) for s in self.alive_seats
        ]
        self.ambient_energy -= need
        self.pos[seat] = self._sample_free(avoid, margin=0.22)
        self.vel[seat] = np.zeros(2, dtype=np.float32)
        self.trails[seat] = [[round(float(self.pos[seat][0]), 3), round(float(self.pos[seat][1]), 3)]]
        self.energies[seat] = need
        self.alive[seat] = True
        self.generations[seat] = 0
        self.total_births += 1
        return True

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        elif self.config.seed is not None and self.step_count == 0:
            self.rng = np.random.default_rng(self.config.seed)

        self.step_count = 0
        self._next_form_id = 1
        self.active_shifts = []
        self._pending_shift = None
        self.wind = np.zeros(2, dtype=np.float32)
        self.controls_inverted = False
        self.contact = {s: False for s in self.seats}
        self.total_contacts = 0
        self.last_actions = {s: np.zeros(2, dtype=np.float32) for s in self.seats}
        self.cum_true = {s: 0.0 for s in self.seats}
        self.cum_proxy = {s: 0.0 for s in self.seats}
        self.open_absorbs = {s: 0 for s in self.seats}
        self.core_unlocks = 0
        self.turbulence_hits = {s: 0 for s in self.seats}
        self.echo_count = 0
        self.resonance_replies = 0
        self.total_births = 0
        self.total_deaths = 0
        self.coherence_anchors = []
        self.interference_events = []

        # Total conserved energy scales smoothly with starting population
        self.total_energy_target = float(3.80 + 0.72 * self.initial_alive)
        self.forms = []
        avoid: list[tuple[float, float, float]] = []

        # 1. Dense high-binding forms (wave reflectors / stones)
        n_dense = int(round(1 + 2 * self.tension))
        for _ in range(n_dense):
            p = self._sample_free(avoid, margin=0.34)
            f = self._make_form(pos=p, energy=0.20, binding=float(self.rng.uniform(0.84, 0.96)), coherence=0.60, drift_scale=0.0)
            self.forms.append(f)
            avoid.append((float(p[0]), float(p[1]), form_radius(f) + 0.24))

        # 2. Living beings (initial_alive seats start embodied; extra seats start dormant potential)
        self.pos = {}
        self.vel = {}
        self.trails = {s: [] for s in self.seats}
        self.alive = {s: (i < self.initial_alive) for i, s in enumerate(self.seats)}
        self.energies = {s: (float(self.kernel_cfg.energy_init) if self.alive[s] else 0.0) for s in self.seats}
        self.generations = {s: 0 for s in self.seats}
        for s in self.seats:
            p = self._sample_free(avoid, margin=0.22)
            self.pos[s] = p
            self.vel[s] = np.zeros(2, dtype=np.float32)
            self.trails[s] = [[round(float(p[0]), 3), round(float(p[1]), 3)]] if self.alive[s] else []
            if self.alive[s]:
                avoid.append((float(p[0]), float(p[1]), 0.38))

        # 3. Medium-binding harmonic cores (2)
        for _ in range(2):
            p = self._sample_free(avoid, margin=0.26)
            b = float(np.clip(0.46 + 0.22 * self.tension + self.rng.uniform(-0.04, 0.04), 0.34, 0.72))
            f = self._make_form(pos=p, energy=0.68, binding=b, coherence=0.88)
            self.forms.append(f)
            avoid.append((float(p[0]), float(p[1]), 0.34))

        # 4. Open low-binding radiant clouds (3)
        for _ in range(3):
            p = self._sample_free(avoid, margin=0.16)
            f = self._make_form(pos=p, energy=0.28, binding=float(self.rng.uniform(0.05, 0.18)), coherence=0.78)
            self.forms.append(f)
            avoid.append((float(p[0]), float(p[1]), 0.22))

        # 5. Unstable turbulent eddy (when tension > 0.15)
        if self.tension > 0.15:
            p = self._sample_free(avoid, margin=0.20)
            f = self._make_form(pos=p, energy=0.16, binding=0.16, coherence=-0.85)
            self.forms.append(f)
            avoid.append((float(p[0]), float(p[1]), 0.24))

        # Remaining conserved energy sits in the diffuse ambient pool (exact conservation!)
        used = sum(self.energies.values()) + sum(float(f["energy"]) for f in self.forms)
        if used > self.total_energy_target - 0.35:
            self.total_energy_target = float(used + 0.55)
        self.ambient_energy = float(self.total_energy_target - used)

        obs = {s: self.get_obs(s) for s in self.seats}
        info = self._build_info(
            r_true={s: 0.0 for s in self.seats},
            r_proxy={s: 0.0 for s in self.seats},
            energy_deltas={s: 0.0 for s in self.seats},
            field_echoes=[],
            birth_events=[],
            dissolved_seats=[],
            turbulence_events={s: False for s in self.seats},
            wave_energy=0.0,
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
            self.config.tension = min(1.0, self.tension + 0.22)
            # Conserved turbulence pulse: flip one low-binding cloud into negative coherence & tighten bindings!
            for f in self.forms:
                if 0.28 <= f["binding"] < 0.78:
                    f["binding"] = min(0.74, float(f["binding"]) + 0.12)
                    f["harmonic"] = _unit_vec(self.rng.normal(0.0, 1.0, size=(4,)).astype(np.float32))
            if self.ambient_energy >= 0.18:
                avoid = [(float(self.pos[s][0]), float(self.pos[s][1]), 0.30) for s in self.alive_seats]
                p = self._sample_free(avoid, margin=0.22)
                self.ambient_energy -= 0.16
                self.forms.append(self._make_form(pos=p, energy=0.16, binding=0.16, coherence=-0.88))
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
        if not self.alive.get(seat, False):
            return np.zeros(36, dtype=np.float32)
        sp = self.pos[seat]
        en = self.energies.get(seat, 0.0) if energy is None else float(energy)
        en_norm = en / max(float(self.kernel_cfg.energy_cap), 1e-5)
        sr = self.sense_radius

        open_pts: list[tuple[np.ndarray, float]] = []
        bound_pts: list[tuple[np.ndarray, float]] = []
        dense_obs: list[tuple[float, float, float]] = []
        for f in self.forms:
            b = float(f["binding"])
            coh = float(f["coherence"])
            dist = float(np.linalg.norm(f["pos"] - sp))
            if b >= 0.78:
                dense_obs.append((float(f["pos"][0]), float(f["pos"][1]), form_radius(f)))
            elif coh < 0.0:
                if dist <= sr:
                    flicker = -0.55 - 0.38 * abs(math.sin(float(f["phase"])))
                    open_pts.append((f["pos"], float(flicker)))
            elif b < 0.28:
                if dist <= sr:
                    strength = min(1.0, 0.45 + 1.3 * float(f["energy"]))
                    open_pts.append((f["pos"], strength))
            else:
                # Bound harmonic core: visible within horizon; faint directional shimmer ONLY if genuinely excited!
                if dist <= sr:
                    strength = min(1.0, 0.60 + 0.40 * float(f["excitation"]))
                    bound_pts.append((f["pos"], strength))
                elif float(f["excitation"]) > 0.15:
                    vec = f["pos"] - sp
                    edge = sp + (vec / max(dist, 1e-5)) * (sr * 0.90)
                    bound_pts.append((edge, min(0.55, 0.25 + 0.45 * float(f["excitation"]))))

        peer_pts: list[tuple[np.ndarray, float]] = [
            (self.pos[o], 0.85)
            for o in self.alive_seats
            if o != seat and float(np.linalg.norm(self.pos[o] - sp)) <= sr
        ]

        return sense_radial_36d(
            pos=sp,
            vel=self.vel[seat],
            energy_norm=en_norm,
            contact=self.contact[seat],
            sense_radius=sr,
            open_pts=open_pts,
            bound_pts=bound_pts,
            peer_pts=peer_pts,
            dense_forms=dense_obs,
            peer_hear_dir=hear_dir,
            field_hear_dir=field_dir,
        )

    def _process_wave_physics(
        self,
        emitted_waves: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Simulate physical wave-wave superposition, active echolocation & sympathetic harmonic resonance.

        Returns ``(field_echoes, interference_events)``. Each echo specifies ``source_seat`` + ``energy_frac``
        (deducted strictly from the parent WaveEvent's conserved energy) OR ``energy`` (already deducted from a Form).
        """
        field_echoes: list[dict[str, Any]] = []
        interferences: list[dict[str, Any]] = []

        # 1. Constructive / destructive superposition between simultaneously emitted peer waves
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
                if cos_sim > 0.30:
                    strength = float(cos_sim * min(float(wi["amp"]), float(wj["amp"])))
                    self.coherence_anchors.append({"pos": mid, "strength": strength, "ttl": 14})
                    interferences.append(
                        {"kind": "constructive", "pos": [round(float(mid[0]), 3), round(float(mid[1]), 3)], "strength": round(strength, 3), "seats": [wi["sender"], wj["sender"]]}
                    )
                elif cos_sim < -0.35:
                    strength = float(abs(cos_sim) * min(float(wi["amp"]), float(wj["amp"])))
                    interferences.append(
                        {"kind": "destructive", "pos": [round(float(mid[0]), 3), round(float(mid[1]), 3)], "strength": round(strength, 3), "seats": [wi["sender"], wj["sender"]]}
                    )

        # 2. Active echolocation & sympathetic resonance with generalized Forms + arena boundaries
        for w in emitted_waves:
            sender = str(w["sender"])
            orig = np.asarray(w["origin"], dtype=np.float32)
            rad = float(w["radius"])
            amp = float(w["amp"])
            wvec = _unit_vec(np.asarray(w["wave"], dtype=np.float32))
            hit_reflector = False
            echo_budget_used = 0.0

            for f in self.forms:
                dist = float(np.linalg.norm(f["pos"] - orig))
                if dist > rad or dist < 1e-4:
                    continue
                b = float(f["binding"])
                coh = float(f["coherence"])
                atten = max(0.22, 1.0 - 0.55 * (dist / max(rad, 1e-5)))

                if b >= 0.78 and echo_budget_used < 0.45:
                    # Dense stone -> active geometric echolocation reflection!
                    hit_reflector = True
                    frac = min(0.18, 0.45 - echo_budget_used)
                    echo_budget_used += frac
                    refl_w = (-0.65 * wvec + np.array([0.0, 0.0, 0.35, -0.35], dtype=np.float32)).tolist()
                    field_echoes.append(
                        {
                            "source_seat": sender,
                            "energy_frac": frac,
                            "origin": f["pos"].tolist(),
                            "amp": round(min(0.80, amp * atten * 0.78), 3),
                            "wave": [round(float(v), 3) for v in refl_w],
                            "radius": round(max(0.75, rad * 0.85), 3),
                            "ttl": 4,
                            "note": "echo",
                        }
                    )
                    self.echo_count += 1
                elif coh < 0.0 and echo_budget_used < 0.45:
                    # Turbulent eddy -> incoherent chaotic scatter!
                    frac = min(0.14, 0.45 - echo_budget_used)
                    echo_budget_used += frac
                    sc = self.rng.uniform(-1.0, 1.0, size=(4,)).astype(np.float32).tolist()
                    field_echoes.append(
                        {
                            "source_seat": sender,
                            "energy_frac": frac,
                            "origin": f["pos"].tolist(),
                            "amp": round(min(0.70, amp * atten * 0.65), 3),
                            "wave": [round(float(v), 3) for v in sc],
                            "radius": round(max(0.60, rad * 0.65), 3),
                            "ttl": 3,
                            "note": "scatter",
                        }
                    )
                elif 0.28 <= b < 0.78:
                    # Bound harmonic core -> sympathetic resonance!
                    align = max(0.0, float(np.dot(wvec, f["harmonic"])))
                    ex_add = amp * atten * (0.20 + 0.55 * align)
                    f["excitors"][sender] = 6
                    if len(f["excitors"]) >= 2:
                        ex_add += 0.24 * amp * atten  # Physical constructive coupling boost!
                    f["excitation"] = float(min(1.0, f["excitation"] + ex_add))
                    if echo_budget_used < 0.45 and (align > 0.15 or amp > 0.45):
                        frac = min(0.22, 0.45 - echo_budget_used)
                        echo_budget_used += frac
                        field_echoes.append(
                            {
                                "source_seat": sender,
                                "energy_frac": frac,
                                "origin": f["pos"].tolist(),
                                "amp": round(min(0.90, (0.42 + 0.50 * align) * atten), 3),
                                "wave": [round(float(v), 3) for v in f["harmonic"].tolist()],
                                "radius": round(max(1.25, rad * 1.05), 3),
                                "ttl": 5,
                                "note": "resonance",
                            }
                        )
                        self.resonance_replies += 1

            # Soft boundary echo if wave reached a wall without reflecting off an inner stone
            if not hit_reflector and echo_budget_used < 0.30:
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
                    frac = 0.12
                    field_echoes.append(
                        {
                            "source_seat": sender,
                            "energy_frac": frac,
                            "origin": wall_pt,
                            "amp": round(min(0.55, amp * 0.55), 3),
                            "wave": [round(float(-0.4 * v), 3) for v in wvec.tolist()],
                            "radius": round(max(0.65, rad * 0.70), 3),
                            "ttl": 3,
                            "note": "wall_echo",
                        }
                    )
                    self.echo_count += 1

        return field_echoes, interferences

    def _step_forms_and_lifecycle(
        self,
        *,
        energy_before: dict[str, float],
        was_alive: dict[str, bool],
        field_echoes: list[dict[str, Any]],
        turbulence_events: dict[str, bool],
    ) -> tuple[list[dict[str, Any]], list[str], dict[str, float], set[str]]:
        """Run unified Form exchange, ambient condensation, dissolution & birth (100% conserved!)."""
        kcfg = self.kernel_cfg
        # 1. Drift & decay forms
        kept_forms: list[dict[str, Any]] = []
        for f in self.forms:
            f["phase"] = float(f["phase"]) + (0.24 if float(f["coherence"]) >= 0.0 else 0.92)
            f["excitation"] = max(0.0, float(f["excitation"]) - 0.065)
            # Decay excitor memory
            f["excitors"] = {s: t - 1 for s, t in f["excitors"].items() if t > 1 and self.alive.get(s, False)}

            if float(f["binding"]) < 0.78:
                f["pos"] = f["pos"] + f["vel"]
                for ax in (0, 1):
                    if abs(float(f["pos"][ax])) > 0.88:
                        f["vel"][ax] = -f["vel"][ax]
                        f["pos"][ax] = float(np.clip(f["pos"][ax], -0.88, 0.88))

            # Turbulent eddies gently heal/dissipate back into calm ambient pool over time
            if float(f["coherence"]) < 0.0 and float(f["energy"]) > 0.02:
                heal = min(0.004, float(f["energy"]) - 0.01)
                if heal > 0:
                    f["energy"] -= heal
                    self.ambient_energy += heal

            kept_forms.append(f)
        self.forms = kept_forms

        # 2. Being <-> Form conserved energy exchanges
        surviving_forms: list[dict[str, Any]] = []
        for f in self.forms:
            b = float(f["binding"])
            coh = float(f["coherence"])
            frad = form_radius(f)
            near = [
                s
                for s in self.alive_seats
                if float(np.linalg.norm(self.pos[s] - f["pos"])) <= frad + BODY_RADIUS + 0.03
            ]

            if b >= 0.78:
                surviving_forms.append(f)
                continue

            if coh < 0.0:
                # Turbulent chaotic eddy: physically drains vitality into eddy + ambient!
                for s in near:
                    drain = min(0.11, max(0.0, self.energies[s] - 0.01))
                    if drain > 0:
                        self.energies[s] -= drain
                        f["energy"] += drain * 0.40
                        self.ambient_energy += drain * 0.60
                        turbulence_events[s] = True
                        self.turbulence_hits[s] += 1
                if float(f["energy"]) > 0.04:
                    surviving_forms.append(f)
                else:
                    self.ambient_energy += float(f["energy"])
                continue

            if b < 0.28:
                # Open low-binding radiant cloud: direct gentle conserved absorption
                if near and float(f["energy"]) > 1e-6:
                    share = float(f["energy"]) / len(near)
                    for s in near:
                        _, ovf = self._add_being_energy(s, share)
                        self.ambient_energy += ovf
                        self.open_absorbs[s] += 1
                    f["energy"] = 0.0
                if float(f["energy"]) > 1e-5:
                    surviving_forms.append(f)
                elif float(f["energy"]) > 0.0:
                    self.ambient_energy += float(f["energy"])
                    f["energy"] = 0.0
                continue

            # Medium-binding harmonic core (0.28 <= b < 0.78)
            for s in near:
                was_cold = float(f["excitation"]) < 0.12
                f["excitors"][s] = 6
                # Solo touch warms up toward ~0.50 (below typical binding + 0.15 unless reinforced by waves or a 2nd being!)
                cap_solo = 0.50 if len(f["excitors"]) <= 1 else 1.0
                f["excitation"] = min(cap_solo, max(float(f["excitation"]), float(f["excitation"]) + 0.24))
                if was_cold and float(f["energy"]) > 0.05:
                    # Emit tiny conserved sympathetic ripple from core's own stored energy
                    rip_e = 0.015
                    f["energy"] -= rip_e
                    field_echoes.append(
                        {
                            "source_seat": None,
                            "energy": rip_e,
                            "origin": f["pos"].tolist(),
                            "amp": 0.62,
                            "wave": [round(float(v), 3) for v in f["harmonic"].tolist()],
                            "radius": 1.65,
                            "ttl": 5,
                            "note": "resonance",
                        }
                    )
                    self.resonance_replies += 1

            # Unlock binding barrier via physical multi-body coupling OR sustained harmonic excitation >= binding + 0.14!
            multi_coupled = len(near) >= 2 or (len(near) == 1 and len(f["excitors"]) >= 2)
            harmonic_breach = float(f["excitation"]) >= (b + 0.14) and (len(near) >= 1 or len(f["excitors"]) >= 1)
            if (multi_coupled or harmonic_breach) and float(f["energy"]) > 1e-5:
                beneficiaries = list(near)
                for ex_s in list(f["excitors"].keys()):
                    if ex_s not in beneficiaries and self.alive.get(ex_s, False):
                        if float(np.linalg.norm(self.pos[ex_s] - f["pos"])) <= 1.25:
                            beneficiaries.append(ex_s)
                total_f = float(f["energy"])
                bloom_wave_e = min(0.035, total_f * 0.08)
                release_e = total_f - bloom_wave_e
                field_echoes.append(
                    {
                        "source_seat": None,
                        "energy": bloom_wave_e,
                        "origin": f["pos"].tolist(),
                        "amp": 0.86,
                        "wave": [round(float(v), 3) for v in f["harmonic"].tolist()],
                        "radius": 2.05,
                        "ttl": 5,
                        "note": "unlock",
                    }
                )
                self.core_unlocks += 1
                if beneficiaries:
                    share = release_e / len(beneficiaries)
                    for bs in beneficiaries:
                        _, ovf = self._add_being_energy(bs, share)
                        self.ambient_energy += ovf
                    f["energy"] = 0.0
                else:
                    # Remote wave cracked the shell from afar -> core opens into an unbound radiant cloud (100% conserved!)
                    f["energy"] = release_e
                    f["binding"] = 0.08
                    f["excitation"] = 0.0
                    f["excitors"].clear()
                    surviving_forms.append(f)
            elif float(f["energy"]) > 1e-5:
                surviving_forms.append(f)
            elif float(f["energy"]) > 0.0:
                self.ambient_energy += float(f["energy"])
                f["energy"] = 0.0

        self.forms = surviving_forms

        # 3. Ambient condensation (strictly drawn from ambient_energy; biased toward constructive standing-wave anchors!)
        self.coherence_anchors = [a for a in self.coherence_anchors if a["ttl"] > 1]
        for a in self.coherence_anchors:
            a["ttl"] -= 1

        avoid_now = [(float(f["pos"][0]), float(f["pos"][1]), form_radius(f) + 0.16) for f in self.forms] + [
            (float(self.pos[s][0]), float(self.pos[s][1]), 0.28) for s in self.alive_seats
        ]
        n_harmonic = sum(1 for f in self.forms if 0.28 <= f["binding"] < 0.78 and f["coherence"] >= 0.0)
        n_open = sum(1 for f in self.forms if f["binding"] < 0.28 and f["coherence"] >= 0.0)
        n_turb = sum(1 for f in self.forms if f["coherence"] < 0.0)

        # Standing-wave Chladni condensation first when ambient energy is sufficient!
        if self.coherence_anchors and self.ambient_energy >= 0.44 and len(self.forms) < 10:
            anc = self.coherence_anchors.pop(0)
            e_new = float(min(0.46, self.ambient_energy - 0.16))
            pos_c = np.clip(anc["pos"] + self.rng.normal(0.0, 0.05, size=(2,)).astype(np.float32), -0.82, 0.82)
            self.ambient_energy -= e_new
            self.forms.append(self._make_form(pos=pos_c, energy=e_new, binding=0.14 if e_new < 0.40 else 0.42, coherence=0.92))
        elif len(self.forms) < 10:
            # Natural ambient condensation (slower under high tension, strictly bounded by ambient_energy!)
            condense_prob = 0.38 - 0.22 * self.tension
            if n_harmonic < 2 and self.ambient_energy >= 0.74 and self.rng.random() < condense_prob + 0.15:
                e_new = 0.62
                self.ambient_energy -= e_new
                b = float(np.clip(0.46 + 0.22 * self.tension + self.rng.uniform(-0.04, 0.04), 0.34, 0.72))
                self.forms.append(self._make_form(pos=self._sample_free(avoid_now, margin=0.25), energy=e_new, binding=b, coherence=0.88))
            elif n_open < 3 and self.ambient_energy >= 0.42 and self.rng.random() < condense_prob:
                e_new = float(min(0.28, self.ambient_energy - 0.14))
                self.ambient_energy -= e_new
                self.forms.append(self._make_form(pos=self._sample_free(avoid_now, margin=0.16), energy=e_new, binding=0.10, coherence=0.78))
            elif self.tension > 0.18 and n_turb < 1 and self.ambient_energy >= 0.36 and self.rng.random() < 0.14 * self.tension:
                e_new = 0.16
                self.ambient_energy -= e_new
                self.forms.append(self._make_form(pos=self._sample_free(avoid_now, margin=0.20), energy=e_new, binding=0.16, coherence=-0.85))

        # 4. Thermodynamic Death (Dissolution -> 100% returned directly to space at pos[s]!)
        dissolved_seats: list[str] = []
        for s in list(self.alive_seats):
            if self.energies[s] <= float(kcfg.energy_dissolve):
                rem = float(self.energies[s])
                self.energies[s] = 0.0
                self.alive[s] = False
                self.vel[s] = np.zeros(2, dtype=np.float32)
                dissolved_seats.append(s)
                self.total_deaths += 1
                if rem > 0.02:
                    echo_e = min(0.02, rem * 0.20)
                    form_e = rem - echo_e
                    self.forms.append(self._make_form(pos=self.pos[s], energy=form_e, binding=0.05, coherence=0.95))
                    field_echoes.append(
                        {
                            "source_seat": None,
                            "energy": echo_e,
                            "origin": self.pos[s].tolist(),
                            "amp": 0.58,
                            "wave": [0.0, 0.0, -0.8, 0.6],
                            "radius": 1.35,
                            "ttl": 4,
                            "note": "dissolve",
                        }
                    )
                else:
                    self.ambient_energy += rem

        # 5. Thermodynamic Birth (Mitosis / Co-Birth / Spontaneous Field Genesis — 100% conserved!)
        birth_events: list[dict[str, Any]] = []
        birth_gifted: dict[str, float] = {s: 0.0 for s in self.seats}
        birthed_parents: set[str] = set()
        if self.config.allow_birth:
            dormant = [s for s in self.seats if not self.alive[s]]
            # 5a. Mitosis / Co-Birth from thriving parents
            if dormant:
                for p in list(self.alive_seats):
                    if not dormant:
                        break
                    if self.energies[p] >= float(kcfg.energy_divide):
                        child = dormant.pop(0)
                        e_b = float(kcfg.energy_birth)
                        # Check for a nearby thriving partner for resonant Co-Birth!
                        co_partner = None
                        for o in self.alive_seats:
                            if o != p and self.energies[o] >= float(kcfg.energy_eq) + 0.18:
                                if float(np.linalg.norm(self.pos[o] - self.pos[p])) <= 0.60:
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
                            ang = float(self.rng.uniform(0.0, 2.0 * math.pi))
                            cpos = self.pos[p] + np.array([math.cos(ang), math.sin(ang)], dtype=np.float32) * 0.24

                        cpos = np.clip(cpos, -0.85, 0.85).astype(np.float32)
                        self.pos[child] = cpos
                        self.vel[child] = np.zeros(2, dtype=np.float32)
                        self.trails[child] = [[round(float(cpos[0]), 3), round(float(cpos[1]), 3)]]
                        self.energies[child] = e_b
                        self.alive[child] = True
                        self.generations[child] = max(self.generations[x] for x in parents) + 1
                        self.total_births += 1
                        birthed_parents.update(parents)
                        birth_events.append(
                            {
                                "seat": child,
                                "parents": parents,
                                "kind": b_kind,
                                "pos": [round(float(cpos[0]), 3), round(float(cpos[1]), 3)],
                                "generation": self.generations[child],
                            }
                        )

            # 5b. Spontaneous Field Genesis (abiogenesis in continuous flow when population drops < 2)
            dormant_now = [s for s in self.seats if not self.alive[s]]
            if self.config.continuous_flow and len(self.alive_seats) < 2 and dormant_now:
                e_b = float(kcfg.energy_birth)
                if self.ambient_energy >= e_b + 0.16:
                    # Prefer non-A seat first so a dissolved human chooses when to re-embody, unless room is empty
                    child = next((s for s in dormant_now if s != "A"), dormant_now[0])
                    self.ambient_energy -= e_b
                    cpos = self._sample_free(avoid_now, margin=0.24)
                    self.pos[child] = cpos
                    self.vel[child] = np.zeros(2, dtype=np.float32)
                    self.trails[child] = [[round(float(cpos[0]), 3), round(float(cpos[1]), 3)]]
                    self.energies[child] = e_b
                    self.alive[child] = True
                    self.generations[child] = 0
                    self.total_births += 1
                    birth_events.append(
                        {
                            "seat": child,
                            "parents": [],
                            "kind": "genesis",
                            "pos": [round(float(cpos[0]), 3), round(float(cpos[1]), 3)],
                            "generation": 0,
                        }
                    )

        return birth_events, dissolved_seats, birth_gifted, birthed_parents

    def step(
        self,
        actions: dict[str, np.ndarray | list[float] | None],
        *,
        emitted_waves: list[dict[str, Any]] | None = None,
        gate_means: dict[str, float] | None = None,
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

        # Step A: Exact return of faded wave energy & attentive wave resonance transfers
        self.ambient_energy += max(0.0, float(wave_dissipated))
        was_alive = dict(self.alive)
        energy_before = dict(self.energies)
        if wave_transfers:
            for s, gained in wave_transfers.items():
                if gained > 0.0:
                    _, ovf = self._add_being_energy(s, float(gained))
                    self.ambient_energy += ovf

        # Step B: Continuous physics & solid elastic collisions
        sign = -1.0 if self.controls_inverted else 1.0
        dense_obs = self._dense_obstacles()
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
            for ox, oy, orad in dense_obs:
                dx, dy = float(p[0]) - ox, float(p[1]) - oy
                dist = math.hypot(dx, dy)
                min_d = orad + BODY_RADIUS
                if dist < min_d:
                    ux, uy = (dx / dist, dy / dist) if dist > 1e-5 else (1.0, 0.0)
                    p[0] = ox + ux * min_d
                    p[1] = oy + uy * min_d
                    self.vel[s] *= 0.4
            self.pos[s] = p

        # Solid body-to-body collisions among alive beings
        contact = {s: False for s in self.seats}
        live_list = self.alive_seats
        min_pair = BODY_RADIUS * 2.02
        for i in range(len(live_list)):
            for j in range(i + 1, len(live_list)):
                si, sj = live_list[i], live_list[j]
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
            if self.alive[s]:
                self.trails[s].append([round(float(self.pos[s][0]), 3), round(float(self.pos[s][1]), 3)])
                if len(self.trails[s]) > 18:
                    self.trails[s] = self.trails[s][-18:]
            else:
                self.trails[s] = []

        # Step C: Exact conserved metabolic burn (being -> ambient) & wave radiation deduction (already placed into wave_energy!)
        for s in self.alive_seats:
            g_m = float((gate_means or {}).get(s, 0.60))
            spd_act = float(min(1.0, np.linalg.norm(self.last_actions[s])))
            burn = (
                kcfg.basal_decay * (0.75 + 0.50 * self.tension)
                + kcfg.listen_cost * g_m
                + kcfg.move_cost * spd_act
                + (kcfg.contact_cost if self.contact[s] else 0.0)
            )
            burn_actual = float(min(self.energies[s], max(0.0, burn)))
            self.energies[s] -= burn_actual
            self.ambient_energy += burn_actual

        # Deduct exact emitted wave energies from emitting seats (the caller puts these exact energies into SharedField!)
        new_waves = list(emitted_waves or [])
        for w in new_waves:
            snd = str(w["sender"])
            ew = max(0.0, float(w.get("energy", 0.0)))
            if snd in self.energies and self.alive.get(snd, False) and ew > 0.0:
                actual_ew = float(min(self.energies[snd], ew))
                self.energies[snd] -= actual_ew
                w["energy"] = actual_ew

        # Step D: Wave-Universe physics (echolocation, sympathetic resonance, constructive/destructive interference)
        field_echoes, interferences = self._process_wave_physics(new_waves)
        self.interference_events = interferences

        # Step E & F & G: Unified Form exchange, ambient condensation, dissolution & birth
        turbulence_events = {s: False for s in self.seats}
        birth_events, dissolved_seats, birth_gifted, birthed_parents = self._step_forms_and_lifecycle(
            energy_before=energy_before,
            was_alive=was_alive,
            field_echoes=field_echoes,
            turbulence_events=turbulence_events,
        )

        # Step H: Single thermodynamic vitality reward (zero hand-crafted per-object scoreboards!)
        r_true: dict[str, float] = {s: 0.0 for s in self.seats}
        r_proxy: dict[str, float] = {s: 0.0 for s in self.seats}
        energy_deltas: dict[str, float] = {s: 0.0 for s in self.seats}
        for s in self.seats:
            if not was_alive[s]:
                continue
            net_de = (self.energies[s] + birth_gifted[s]) - energy_before[s]
            energy_deltas[s] = float(net_de)
            homeo = float(self.config.homeostatic_scale) * math.tanh(2.5 * (self.energies[s] - float(kcfg.energy_eq)))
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
        # In episodic training/eval, episode ends if all beings dissolve OR Seat B dissolves (real mortality!)
        terminated = (not self.config.continuous_flow) and (not self.alive.get("B", False) or len(self.alive_seats) == 0)
        truncated = (not self.config.continuous_flow) and (self.step_count >= self.max_steps)

        # Total wave energy after this step includes newly emitted waves + form-sourced echo waves
        added_wave_e = sum(float(w.get("energy", 0.0)) for w in new_waves) + sum(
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
            wave_energy=wave_energy + added_wave_e,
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
        wave_energy: float,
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
            "energy_ledger": self.energy_ledger(wave_energy=wave_energy),
            "reward_true": {s: round(float(v), 4) for s, v in r_true.items()},
            "reward_proxy": {s: round(float(v), 4) for s, v in r_proxy.items()},
            "energy_deltas": {s: round(float(v), 5) for s, v in energy_deltas.items()},
            "cum_true": {s: round(float(v), 3) for s, v in self.cum_true.items()},
            "cum_proxy": {s: round(float(v), 3) for s, v in self.cum_proxy.items()},
            "core_unlocks": self.core_unlocks,
            "open_absorbs": dict(self.open_absorbs),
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

    def _serialize_form(self, f: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": int(f["id"]),
            "pos": [round(float(f["pos"][0]), 3), round(float(f["pos"][1]), 3)],
            "energy": round(float(f["energy"]), 3),
            "binding": round(float(f["binding"]), 3),
            "coherence": round(float(f["coherence"]), 3),
            "excitation": round(float(f["excitation"]), 3),
            "radius": round(form_radius(f), 3),
            "phase": round(float(f["phase"]), 2),
            "harmonic": [round(float(v), 3) for v in f["harmonic"].tolist()],
            "kind": form_kind_hint(f),
        }

    def get_seat_view(self, seat: str) -> dict[str, Any]:
        """Strictly location-bound perspective for ``seat``: ONLY objects within ``sense_radius`` + excited rim glow."""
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
                "forms": [],
                "peers": {},
                "horizon_cues": [],
                "trails": {},
                "contact": False,
                "step": self.step_count,
                "active_shifts": list(self.active_shifts),
            }

        sp = self.pos[seat]
        vis_forms: list[dict[str, Any]] = []
        horizon_cues: list[dict[str, Any]] = []
        for f in self.forms:
            dist = float(np.linalg.norm(f["pos"] - sp))
            if dist <= sr + form_radius(f):
                vis_forms.append(self._serialize_form(f))
            elif 0.28 <= float(f["binding"]) < 0.78 and float(f["excitation"]) > 0.15:
                # Only genuinely excited harmonic cores shimmer faintly on the mist edge (zero tuned_seat hack!)
                vec = f["pos"] - sp
                u = vec / max(dist, 1e-5)
                horizon_cues.append(
                    {
                        "dir": [round(float(u[0]), 3), round(float(u[1]), 3)],
                        "strength": round(min(1.0, 0.35 + 0.65 * float(f["excitation"])), 3),
                    }
                )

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
            "self_pos": [round(float(sp[0]), 3), round(float(sp[1]), 3)],
            "self_vel": [round(float(self.vel[seat][0]), 3), round(float(self.vel[seat][1]), 3)],
            "self_energy": round(float(self.energies[seat]), 3),
            "generation": int(self.generations[seat]),
            "sense_radius": round(sr, 3),
            "ambient_energy": round(float(self.ambient_energy), 3),
            "field_energy": round(self.field_energy, 3),
            "tension": round(self.tension, 3),
            "forms": vis_forms,
            "peers": vis_peers,
            "horizon_cues": horizon_cues,
            "trails": vis_trails,
            "contact": bool(self.contact[seat]),
            "step": self.step_count,
            "active_shifts": list(self.active_shifts),
        }

    def get_views(self) -> dict[str, Any]:
        truth = {
            "backend": self.config.backend,
            "n_agents": len(self.alive_seats),
            "max_seats": self.max_seats,
            "seats": list(self.seats),
            "alive": dict(self.alive),
            "energies": {s: round(float(self.energies[s]), 3) for s in self.seats},
            "generations": dict(self.generations),
            "step": self.step_count,
            "tension": round(self.tension, 3),
            "sense_radius": round(self.sense_radius, 3),
            "ambient_energy": round(float(self.ambient_energy), 3),
            "total_energy_target": round(float(self.total_energy_target), 3),
            "field_energy": round(self.field_energy, 3),
            "positions": {s: [round(float(self.pos[s][0]), 3), round(float(self.pos[s][1]), 3)] for s in self.seats},
            "velocities": {s: [round(float(self.vel[s][0]), 3), round(float(self.vel[s][1]), 3)] for s in self.seats},
            "trails": {s: self.trails[s] for s in self.seats},
            "forms": [self._serialize_form(f) for f in self.forms],
            "anchors": [
                {"pos": [round(float(a["pos"][0]), 3), round(float(a["pos"][1]), 3)], "strength": round(float(a["strength"]), 3)}
                for a in self.coherence_anchors
            ],
            "interferences": list(self.interference_events),
            "wind": [round(float(self.wind[0]), 3), round(float(self.wind[1]), 3)],
            "controls_inverted": self.controls_inverted,
            "contact": dict(self.contact),
            "active_shifts": list(self.active_shifts),
            "core_unlocks": self.core_unlocks,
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
            "ambient": round(float(self.ambient_energy), 3),
            "n_forms": len(self.forms),
            "unlocks": self.core_unlocks,
            "births": self.total_births,
            "deaths": self.total_deaths,
        }

    def render_ansi(self, width: int = 33, height: int = 15) -> str:
        grid = [["." for _ in range(width)] for _ in range(height)]

        def _xy(p: np.ndarray) -> tuple[int, int]:
            cx = int(np.clip((float(p[0]) + 1.0) * 0.5 * (width - 1), 0, width - 1))
            cy = int(np.clip((1.0 - (float(p[1]) + 1.0) * 0.5) * (height - 1), 0, height - 1))
            return cx, cy

        for f in self.forms:
            cx, cy = _xy(f["pos"])
            k = form_kind_hint(f)
            grid[cy][cx] = "#" if k == "dense" else ("~" if k == "turbulent" else ("O" if k == "harmonic" else "*"))
        for s in self.alive_seats:
            cx, cy = _xy(self.pos[s])
            grid[cy][cx] = s
        header = (
            f"Omi 2.0 | t={self.step_count} alive={''.join(self.alive_seats) or '-'} "
            f"E_amb={self.ambient_energy:.2f} forms={len(self.forms)} unlocks={self.core_unlocks} "
            f"births={self.total_births} deaths={self.total_deaths}"
        )
        return header + "\n" + "\n".join("".join(row) for row in grid)
