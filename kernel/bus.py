"""Conserved Unlabeled Continuous Wave Field: Peer0 / Peer1 / Universe Echoes + real wave energy accounting."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import math
import threading
import time
from typing import Any

import numpy as np


@dataclass
class WaveEvent:
    """Single unlabeled perturbation carrying real conserved energy through the continuous medium."""

    tick: int
    sender: str  # "A" | "B" | "C" | "D" | "field" | "system"
    amp: float = 0.0
    wave: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    origin: list[float] | None = None
    ttl: int = 6
    max_ttl: int = 6
    radius: float = 1.2
    energy: float = 0.0  # Exact conserved energy carried by this wave!
    note: str = ""
    ts: float = field(default_factory=lambda: round(time.time(), 4))
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SharedField:
    """Thread-safe conserved wave medium with zero predefined vocabulary & clean 3-channel separation.

    Every emitted wave carries real conserved energy ``energy >= 0`` drawn from its source:
      - **Slot 0 (`[0..5]`):** Primary peer waves (gated by ``g_peer0``)
      - **Slot 1 (`[6..11]`):** Secondary peer / crowd waves (gated by ``g_peer1``)
      - **Slot 2 (`[12..17]`):** Dedicated **Universe / Field** slot — echolocation reflections off dense
        matter, sympathetic harmonic replies from bound cores, and turbulent scatter (gated strictly by ``g_field``).

    Waves can transfer small real resonance energy to attentive listeners, split off reflected echoes, and
    return 100% of their remaining energy to ``ambient_energy`` when they fade (``advance_tick`` returns the
    exact dissipated joules).
    """

    def __init__(
        self,
        wave_dim: int = 4,
        peer_slots: int = 2,
        field_slots: int = 1,
        seats: tuple[str, ...] = ("A", "B", "C", "D"),
        ripple_ttl: int = 6,
        r_min: float = 0.48,
        r_max: float = 2.40,
        max_history: int = 120,
    ) -> None:
        self.wave_dim = int(wave_dim)
        self.slot_dim = self.wave_dim + 2
        self.peer_slots = int(peer_slots)
        self.field_slots = int(field_slots)
        self.total_slots = self.peer_slots + self.field_slots
        self.msg_dim = self.slot_dim * self.total_slots
        self.seats = tuple(seats)
        self.ripple_ttl = max(1, int(ripple_ttl))
        self.r_min = float(r_min)
        self.r_max = float(r_max)
        self._lock = threading.Lock()
        self._history: deque[WaveEvent] = deque(maxlen=max_history)
        self._waves: list[WaveEvent] = []
        self.tick: int = 0
        self.silent_ticks: int = 0
        self.silent_since: dict[str, int] = {s: 0 for s in self.seats}

    def total_wave_energy(self) -> float:
        with self._lock:
            return float(sum(max(0.0, r.energy) for r in self._waves))

    def peer_order(self, seat: str) -> list[str]:
        if seat not in self.seats:
            return [s for s in self.seats if s != seat]
        idx = self.seats.index(seat)
        n = len(self.seats)
        return [self.seats[(idx + k) % n] for k in range(1, n)]

    def radius_for_amp(self, amp: float) -> float:
        a = max(0.0, min(1.0, float(amp)))
        return self.r_min + a * (self.r_max - self.r_min)

    def reset(
        self,
        seats: tuple[str, ...] | None = None,
        *,
        r_min: float | None = None,
        r_max: float | None = None,
    ) -> None:
        with self._lock:
            if seats is not None:
                self.seats = tuple(seats)
            if r_min is not None:
                self.r_min = float(r_min)
            if r_max is not None:
                self.r_max = float(r_max)
            self._history.clear()
            self._waves.clear()
            self.tick = 0
            self.silent_ticks = 0
            self.silent_since = {s: 0 for s in self.seats}

    def emit(
        self,
        *,
        sender: str,
        amp: float = 0.0,
        wave: tuple[float, ...] | list[float] | np.ndarray | None = None,
        origin: tuple[float, float] | list[float] | np.ndarray | None = None,
        radius: float | None = None,
        ttl: int | None = None,
        energy: float = 0.0,
        note: str = "",
        meta: dict[str, Any] | None = None,
    ) -> WaveEvent:
        w_arr = np.zeros(self.wave_dim, dtype=np.float32)
        if wave is not None:
            raw = np.asarray(wave, dtype=np.float32).reshape(-1)
            k = min(self.wave_dim, raw.shape[0])
            w_arr[:k] = np.clip(raw[:k], -1.0, 1.0)
        a = round(max(0.0, min(1.0, float(amp))), 3)
        orig = [round(float(origin[0]), 3), round(float(origin[1]), 3)] if origin is not None else None
        r_ttl = max(1, int(ttl if ttl is not None else self.ripple_ttl))
        rad = round(float(radius if radius is not None else self.radius_for_amp(a)), 3)
        en = max(0.0, float(energy))
        with self._lock:
            ev = WaveEvent(
                tick=self.tick,
                sender=sender,
                amp=a,
                wave=[round(float(v), 3) for v in w_arr.tolist()],
                origin=orig,
                ttl=r_ttl,
                max_ttl=r_ttl,
                radius=rad,
                energy=en,
                note=note,
                meta=meta or {},
            )
            self._history.append(ev)
            if sender != "system" and a >= 0.05:
                self._waves.append(ev)
                if sender in self.silent_since:
                    self.silent_since[sender] = 0
                self.silent_ticks = 0
            return ev

    def absorb_wave_energy_for(
        self,
        seat: str,
        listener_pos: tuple[float, float] | list[float] | np.ndarray,
        *,
        openness: float = 0.65,
    ) -> float:
        """Transfer a conserved energetic resonance fraction from active peer waves into attentive listener."""
        lx, ly = float(listener_pos[0]), float(listener_pos[1])
        g = max(0.0, min(1.0, float(openness)))
        if g < 0.05:
            return 0.0
        gained = 0.0
        with self._lock:
            for r in self._waves:
                if r.sender in (seat, "field", "system") or r.ttl <= 0 or r.energy <= 1e-6 or r.origin is None:
                    continue
                dist = math.hypot(r.origin[0] - lx, r.origin[1] - ly)
                if dist > r.radius:
                    continue
                spatial_w = max(0.18, 1.0 - 0.65 * (dist / max(r.radius, 1e-5)))
                # Strictly bounded transfer (<= 22% of wave's remaining energy) -> strictly dissipative, zero ping-pong!
                take = min(r.energy * 0.22, 0.012 * g * spatial_w)
                if take > 1e-7:
                    r.energy -= take
                    gained += take
        return float(gained)

    def perceive_for(
        self,
        seat: str,
        listener_pos: tuple[float, float] | list[float] | np.ndarray,
    ) -> tuple[WaveEvent | None, np.ndarray, tuple[float, float], tuple[float, float]]:
        """Perceive spatial waves into ``(strongest_peer, msg_18d, peer_dir_xy, field_dir_xy)``."""
        lx, ly = float(listener_pos[0]), float(listener_pos[1])
        peers = self.peer_order(seat)
        peer_to_slot = {p: min(i, self.peer_slots - 1) for i, p in enumerate(peers)}
        field_slot_idx = self.peer_slots  # Slot 2

        with self._lock:
            out = np.zeros(self.msg_dim, dtype=np.float32)
            strongest_peer: WaveEvent | None = None
            best_peer_w = 0.0
            best_peer_dir = (0.0, 0.0)
            best_field_w = 0.0
            best_field_dir = (0.0, 0.0)

            for r in self._waves:
                if r.sender == seat or r.ttl <= 0 or r.amp < 0.05:
                    continue
                is_field = r.sender == "field"
                if is_field:
                    si = field_slot_idx
                else:
                    si = peer_to_slot.get(r.sender)
                    if si is None:
                        continue

                if r.origin is not None:
                    dx = r.origin[0] - lx
                    dy = r.origin[1] - ly
                    dist = math.hypot(dx, dy)
                    if dist > r.radius:
                        continue
                    ux, uy = (dx / dist, dy / dist) if dist > 1e-5 else (0.0, 0.0)
                    spatial_w = max(0.20, 1.0 - 0.65 * (dist / max(r.radius, 1e-5)))
                else:
                    ux, uy, spatial_w = 0.0, 0.0, 1.0

                decay_w = float(r.ttl) / max(1.0, float(r.max_ttl))
                w = decay_w * spatial_w * r.amp
                if w > 1e-5:
                    off = si * self.slot_dim
                    wv = np.asarray(r.wave, dtype=np.float32)
                    out[off : off + self.wave_dim] += w * wv
                    out[off + self.wave_dim] += w * ux
                    out[off + self.wave_dim + 1] += w * uy

                if is_field:
                    if w >= best_field_w:
                        best_field_w = w
                        best_field_dir = (ux, uy)
                else:
                    if w >= best_peer_w:
                        best_peer_w = w
                        strongest_peer = r
                        best_peer_dir = (ux, uy)

            out = np.tanh(out).astype(np.float32)
            return strongest_peer, out, best_peer_dir, best_field_dir

    def active_waves(self) -> list[dict[str, Any]]:
        """All active waves in spacetime (truth view)."""
        with self._lock:
            return [
                {
                    "sender": r.sender,
                    "amp": r.amp,
                    "wave": r.wave,
                    "origin": r.origin,
                    "ttl": r.ttl,
                    "max_ttl": r.max_ttl,
                    "radius": r.radius,
                    "energy": round(r.energy, 4),
                    "strength": round(r.ttl / max(1, r.max_ttl), 3),
                    "note": r.note,
                }
                for r in self._waves
                if r.ttl > 0 and r.origin is not None
            ]

    def audible_waves_for(
        self,
        seat: str,
        listener_pos: tuple[float, float] | list[float] | np.ndarray,
    ) -> list[dict[str, Any]]:
        """Only waves actually emitted by ``seat`` or physically reaching ``listener_pos`` (strict locality!)."""
        lx, ly = float(listener_pos[0]), float(listener_pos[1])
        out: list[dict[str, Any]] = []
        with self._lock:
            for r in self._waves:
                if r.ttl <= 0 or r.origin is None:
                    continue
                dx = r.origin[0] - lx
                dy = r.origin[1] - ly
                dist = math.hypot(dx, dy)
                if r.sender != seat and dist > r.radius:
                    continue
                ux, uy = (dx / dist, dy / dist) if dist > 1e-5 else (0.0, 0.0)
                out.append(
                    {
                        "sender": r.sender,
                        "amp": r.amp,
                        "wave": r.wave,
                        "origin": r.origin,
                        "rel_dir": [round(ux, 3), round(uy, 3)],
                        "dist": round(dist, 3),
                        "ttl": r.ttl,
                        "max_ttl": r.max_ttl,
                        "radius": r.radius,
                        "energy": round(r.energy, 4),
                        "strength": round(r.ttl / max(1, r.max_ttl), 3),
                        "note": r.note,
                    }
                )
        return out

    def advance_tick(self, emitted_seats: set[str] | None = None) -> tuple[int, float]:
        """Advance wave clock by 1 beat and return ``(tick, dissipated_energy_to_ambient)``."""
        emitted = emitted_seats or set()
        dissipated = 0.0
        with self._lock:
            self.tick += 1
            for s in self.seats:
                self.silent_since[s] = 0 if s in emitted else self.silent_since.get(s, 0) + 1
            if emitted:
                self.silent_ticks = 0
            else:
                self.silent_ticks += 1
            kept: list[WaveEvent] = []
            for r in self._waves:
                r.ttl -= 1
                if r.ttl > 0:
                    kept.append(r)
                else:
                    dissipated += max(0.0, r.energy)
                    r.energy = 0.0
            self._waves = kept
            return self.tick, float(dissipated)

    def apply_step_waves(
        self,
        emitted_waves: list[dict[str, Any]],
        field_echoes: list[dict[str, Any]],
    ) -> tuple[set[str], float]:
        """Publish emitted peer waves & split conserved energy cleanly into reflected/sympathetic field echoes.

        Returns ``(emitted_seats, overflow_to_ambient)`` so total universe energy remains exact to ``1e-12``.
        """
        emitted_seats: set[str] = set()
        parents: dict[str, WaveEvent] = {}
        overflow = 0.0

        for w in emitted_waves:
            snd = str(w["sender"])
            amp = float(w.get("amp", 0.0))
            en = max(0.0, float(w.get("energy", 0.0)))
            if amp < 0.05:
                overflow += en
                continue
            ev = self.emit(
                sender=snd,
                amp=amp,
                wave=w.get("wave"),
                origin=w.get("origin"),
                radius=w.get("radius"),
                ttl=w.get("ttl"),
                energy=en,
                note=str(w.get("note", "")),
                meta=w.get("meta"),
            )
            emitted_seats.add(snd)
            parents[snd] = ev

        for fe in field_echoes:
            amp = max(0.10, float(fe.get("amp", 0.35)))
            src = fe.get("source_seat")
            e_echo = 0.0
            if src is not None:
                p_ev = parents.get(str(src))
                if p_ev is not None and p_ev.energy > 1e-8:
                    frac = max(0.0, min(0.5, float(fe.get("energy_frac", 0.15))))
                    e_echo = min(p_ev.energy, p_ev.energy * frac)
                    p_ev.energy -= e_echo
            else:
                e_echo = max(0.0, float(fe.get("energy", 0.0)))
            self.emit(
                sender="field",
                amp=amp,
                wave=fe.get("wave"),
                origin=fe.get("origin"),
                radius=fe.get("radius"),
                ttl=int(fe.get("ttl", 4)),
                energy=e_echo,
                note=str(fe.get("note", "echo")),
            )

        return emitted_seats, float(overflow)

    def recent(self, n: int = 40) -> list[dict[str, Any]]:
        with self._lock:
            return [e.to_dict() for e in list(self._history)[-n:]]


SharedBus = SharedField
BusEvent = WaveEvent
