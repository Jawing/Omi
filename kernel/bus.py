"""Unlabeled Continuous Perturbation Field: cleanly separated Peer0 / Peer1 / Field slots for arbitrary N."""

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
    """Single unlabeled perturbation radiating through the continuous medium."""

    tick: int
    sender: str  # "A" | "B" | "C" | "D" | ... | "field" | "system"
    amp: float = 0.0
    wave: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0, 0.0])
    origin: list[float] | None = None
    ttl: int = 6
    max_ttl: int = 6
    radius: float = 1.2
    note: str = ""
    ts: float = field(default_factory=lambda: round(time.time(), 4))
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class SharedField:
    """Thread-safe continuous perturbation field with zero predefined vocabulary & clean channel separation.

    Every emitted wave carries:
      - ``amp in [0, 1]``: presence / intensity (maps smoothly to spatial reach ``r_min..r_max``).
      - ``wave in [-1, 1]^4``: unlabeled continuous signature.

    ``perceive_for(seat, pos)`` returns a fixed 3x6 = 18-dim tensor cleanly separating:
      - **Slot 0 (`[0..5]`):** Primary peer waves (gated by ``g_peer0``)
      - **Slot 1 (`[6..11]`):** Secondary peer waves (or 2nd-strongest/crowd peers for ``N >= 4``, gated by ``g_peer1``)
      - **Slot 2 (`[12..17]`):** Dedicated **Field** resonance waves (well warmth/bloom pulses, gated strictly by ``g_field``!)
    Plus separated directional gradients ``peer_dir`` and ``field_dir`` so closing a peer gate NEVER deafens
    the agent to the physical world!
    """

    def __init__(
        self,
        wave_dim: int = 4,
        peer_slots: int = 2,
        field_slots: int = 1,
        seats: tuple[str, ...] = ("A", "B"),
        ripple_ttl: int = 6,
        r_min: float = 0.45,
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

    def perceive_for(
        self,
        seat: str,
        listener_pos: tuple[float, float] | list[float] | np.ndarray,
    ) -> tuple[WaveEvent | None, np.ndarray, tuple[float, float], tuple[float, float]]:
        """Perceive spatial waves into ``(strongest_peer, msg_18d, peer_dir_xy, field_dir_xy)``."""
        lx, ly = float(listener_pos[0]), float(listener_pos[1])
        peers = self.peer_order(seat)
        # Consistent deterministic slot index for N=2,3; for N>=4 extra peers cleanly superpose into slot 1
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
                        "strength": round(r.ttl / max(1, r.max_ttl), 3),
                        "note": r.note,
                    }
                )
        return out

    def advance_tick(self, emitted_seats: set[str] | None = None) -> int:
        emitted = emitted_seats or set()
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
            self._waves = kept
            return self.tick

    def recent(self, n: int = 40) -> list[dict[str, Any]]:
        with self._lock:
            return [e.to_dict() for e in list(self._history)[-n:]]


SharedBus = SharedField
BusEvent = WaveEvent
