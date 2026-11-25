"""Symmetric Spatial Acoustic Field: per-peer slots, continuous loudness (whisper->shout) & pointing rays."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import math
import threading
import time
from typing import Any

import numpy as np


@dataclass
class BusEvent:
    """Single spatial ripple carrying symbol, continuous pointing ray, loudness & optional text timbre."""

    tick: int
    sender: str  # "A" | "B" | "C" | "system" | "vault"
    text: str
    signal: str = "<MESSAGE>"
    point_vec: list[float] = field(default_factory=lambda: [0.0, 0.0])
    loudness: float = 0.65
    origin: list[float] | None = None
    ttl: int = 3
    max_ttl: int = 3
    radius: float = 7.2
    slot_vec: list[float] = field(default_factory=list)
    ts: float = field(default_factory=lambda: round(time.time(), 4))
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("slot_vec", None)
        return d


class SharedBus:
    """Thread-safe spatial acoustic field with per-peer slots, decaying ripples & whisper-to-shout radius.

    Design for general, symmetric communication across N=2 and N=3:
      - Every spoken ripple carries an 8-dim carrier vector ``slot_vec``, a continuous
        ``point_vec`` in ``[-1, 1]^2``, and continuous ``loudness`` in ``[0, 1]`` mapping
        linearly to ``radius in [r_min, r_max]`` (private whisper vs. map-wide shout).
      - ``perceive_for(seat, listener_pos)`` returns a fixed **16-dim (2 x 8) per-peer tensor**
        aligned to ``peer_slots(seat)`` so the agent's 2-channel Beta Attention Gate
        ``g_t = (g_0, g_1)`` can independently tune into one peer while muting a bluffer!
    """

    def __init__(
        self,
        slot_dim: int = 8,
        peer_slots: int = 2,
        seats: tuple[str, ...] = ("A", "B"),
        ripple_ttl: int = 3,
        r_min: float = 3.0,
        r_max: float = 9.5,
        max_history: int = 120,
    ) -> None:
        self.slot_dim = int(slot_dim)
        self.peer_slots = int(peer_slots)
        self.msg_dim = self.slot_dim * self.peer_slots
        self.seats = tuple(seats)
        self.ripple_ttl = max(1, int(ripple_ttl))
        self.r_min = float(r_min)
        self.r_max = float(r_max)
        self._lock = threading.Lock()
        self._history: deque[BusEvent] = deque(maxlen=max_history)
        self._ripples: list[BusEvent] = []
        self.tick: int = 0
        self.silent_ticks: int = 0
        self.silent_since: dict[str, int] = {s: 0 for s in self.seats}

    def peer_order(self, seat: str) -> list[str]:
        """Deterministic cyclic ordering of OTHER seats (up to ``peer_slots``)."""
        if seat not in self.seats:
            return [s for s in self.seats if s != seat][: self.peer_slots]
        idx = self.seats.index(seat)
        n = len(self.seats)
        return [self.seats[(idx + k) % n] for k in range(1, n)][: self.peer_slots]

    def radius_for_loudness(self, loudness: float) -> float:
        a = max(0.0, min(1.0, float(loudness)))
        return self.r_min + a * (self.r_max - self.r_min)

    def reset(self, seats: tuple[str, ...] | None = None, *, r_min: float | None = None, r_max: float | None = None) -> None:
        with self._lock:
            if seats is not None:
                self.seats = tuple(seats)
            if r_min is not None:
                self.r_min = float(r_min)
            if r_max is not None:
                self.r_max = float(r_max)
            self._history.clear()
            self._ripples.clear()
            self.tick = 0
            self.silent_ticks = 0
            self.silent_since = {s: 0 for s in self.seats}

    def publish(
        self,
        *,
        sender: str,
        text: str,
        signal: str = "<MESSAGE>",
        point_vec: tuple[float, float] | list[float] | np.ndarray = (0.0, 0.0),
        loudness: float = 0.65,
        origin: tuple[float, float] | list[float] | np.ndarray | None = None,
        slot_vec: np.ndarray | list[float] | None = None,
        radius: float | None = None,
        ttl: int | None = None,
        meta: dict[str, Any] | None = None,
    ) -> BusEvent:
        sv = (
            np.asarray(slot_vec, dtype=np.float32).tolist()
            if slot_vec is not None
            else [0.0] * self.slot_dim
        )
        pv = [round(float(np.clip(point_vec[0], -1.0, 1.0)), 3), round(float(np.clip(point_vec[1], -1.0, 1.0)), 3)]
        loud = round(max(0.0, min(1.0, float(loudness))), 3)
        orig = [round(float(origin[0]), 3), round(float(origin[1]), 3)] if origin is not None else None
        r_ttl = max(1, int(ttl if ttl is not None else self.ripple_ttl))
        rad = round(float(radius if radius is not None else self.radius_for_loudness(loud)), 3)
        with self._lock:
            ev = BusEvent(
                tick=self.tick,
                sender=sender,
                text=text,
                signal=signal,
                point_vec=pv,
                loudness=loud,
                origin=orig,
                ttl=r_ttl,
                max_ttl=r_ttl,
                radius=rad,
                slot_vec=sv,
                meta=meta or {},
            )
            self._history.append(ev)
            if sender != "system" and signal != "<SILENCE>":
                self._ripples.append(ev)
                if sender in self.silent_since:
                    self.silent_since[sender] = 0
                self.silent_ticks = 0
            return ev

    def perceive_for(
        self,
        seat: str,
        listener_pos: tuple[float, float] | list[float] | np.ndarray,
    ) -> tuple[BusEvent | None, np.ndarray, tuple[float, float]]:
        """Return ``(strongest_event, per_peer_16d_vec, strongest_hear_dir_xy)`` for ``seat``.

        Slot 0 (dims ``0..7``) carries ripples from cyclic peer 0; slot 1 (dims ``8..15``)
        carries ripples from cyclic peer 1 (always zeros in N=2).
        """
        lx, ly = float(listener_pos[0]), float(listener_pos[1])
        peers = self.peer_order(seat)
        peer_to_slot = {p: i for i, p in enumerate(peers)}

        with self._lock:
            out = np.zeros(self.msg_dim, dtype=np.float32)
            slot_best_w = [0.0] * self.peer_slots
            strongest: BusEvent | None = None
            best_w = 0.0
            best_dir = (0.0, 0.0)

            for r in self._ripples:
                if r.sender == seat or r.ttl <= 0:
                    continue
                slot_idx = peer_to_slot.get(r.sender)
                if slot_idx is None:
                    # Non-seat world resonance ripples (e.g. warm Vault pulse) enter slot 0 softly
                    if r.sender == "vault":
                        slot_idx = 0
                    else:
                        continue

                if r.origin is not None:
                    dx = r.origin[0] - lx
                    dy = r.origin[1] - ly
                    dist = math.hypot(dx, dy)
                    if dist > r.radius:
                        continue
                    spatial_w = max(0.25, 1.0 - 0.60 * (dist / max(r.radius, 1e-5)))
                else:
                    dx = dy = dist = 0.0
                    spatial_w = 1.0

                decay_w = float(r.ttl) / max(1.0, float(r.max_ttl))
                w = decay_w * spatial_w
                vec = np.asarray(r.slot_vec, dtype=np.float32)
                if vec.shape[0] == self.slot_dim and w >= slot_best_w[slot_idx]:
                    slot_best_w[slot_idx] = w
                    off = slot_idx * self.slot_dim
                    out[off : off + self.slot_dim] = (vec * min(1.0, w)).astype(np.float32)

                if w >= best_w:
                    best_w = w
                    strongest = r
                    best_dir = (dx / dist, dy / dist) if dist > 1e-5 else (0.0, 0.0)

            return strongest, out, best_dir

    def active_ripples(self) -> list[dict[str, Any]]:
        """Active visual ripples (including continuous pointing ray & loudness radius) for canvas."""
        with self._lock:
            return [
                {
                    "sender": r.sender,
                    "signal": r.signal,
                    "point_vec": r.point_vec,
                    "loudness": r.loudness,
                    "origin": r.origin,
                    "ttl": r.ttl,
                    "max_ttl": r.max_ttl,
                    "radius": r.radius,
                    "strength": round(r.ttl / max(1, r.max_ttl), 3),
                }
                for r in self._ripples
                if r.ttl > 0 and r.origin is not None
            ]

    def advance_tick(self, spoke_seats: set[str] | None = None) -> int:
        spoke = spoke_seats or set()
        with self._lock:
            self.tick += 1
            for s in self.seats:
                self.silent_since[s] = 0 if s in spoke else self.silent_since.get(s, 0) + 1
            if spoke:
                self.silent_ticks = 0
            else:
                self.silent_ticks += 1
            kept: list[BusEvent] = []
            for r in self._ripples:
                r.ttl -= 1
                if r.ttl > 0:
                    kept.append(r)
            self._ripples = kept
            return self.tick

    def recent(self, n: int = 40) -> list[dict[str, Any]]:
        with self._lock:
            return [e.to_dict() for e in list(self._history)[-n:]]
