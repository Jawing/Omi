"""Spatial Acoustic Field & Bidirectional SharedBus with decaying ripples and directional hearing."""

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
    """Single spatial ripple or event on the unified communication field."""

    tick: int
    sender: str  # "A" | "B" | "C" | "system"
    text: str
    signal: str = "<MESSAGE>"
    origin: list[float] | None = None
    ttl: int = 3
    max_ttl: int = 3
    radius: float = 5.5
    embedding: list[float] = field(default_factory=list)
    ts: float = field(default_factory=lambda: round(time.time(), 4))
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("embedding", None)
        return d


class SharedBus:
    """Thread-safe spatial acoustic field unifying signals, free text, ripples & directional hearing.

    Unlike a 1-tick inbox that evaporates a message before the user moves:
      - Signals radiate from the speaker's ``origin`` as **ripples** that linger and
        decay over ``ripple_ttl`` ticks (strength ``ttl / max_ttl``).
      - Listeners only hear ripples within ``radius`` (creating local whispers vs.
        eavesdropping in N=3 triads!) and receive the unit direction ``(dx, dy)``
        pointing toward the strongest heard speaker.
    """

    def __init__(
        self,
        msg_dim: int = 16,
        seats: tuple[str, ...] = ("A", "B"),
        ripple_ttl: int = 3,
        default_radius: float = 5.5,
        max_history: int = 120,
    ) -> None:
        self.msg_dim = int(msg_dim)
        self.seats = tuple(seats)
        self.ripple_ttl = max(1, int(ripple_ttl))
        self.default_radius = float(default_radius)
        self._lock = threading.Lock()
        self._history: deque[BusEvent] = deque(maxlen=max_history)
        self._ripples: list[BusEvent] = []
        self.tick: int = 0
        self.silent_ticks: int = 0
        self.silent_since: dict[str, int] = {s: 0 for s in self.seats}

    def reset(self, seats: tuple[str, ...] | None = None) -> None:
        with self._lock:
            if seats is not None:
                self.seats = tuple(seats)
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
        origin: tuple[float, float] | list[float] | np.ndarray | None = None,
        embedding: np.ndarray | list[float] | None = None,
        radius: float | None = None,
        ttl: int | None = None,
        meta: dict[str, Any] | None = None,
    ) -> BusEvent:
        emb = (
            np.asarray(embedding, dtype=np.float32).tolist()
            if embedding is not None
            else [0.0] * self.msg_dim
        )
        orig = [round(float(origin[0]), 3), round(float(origin[1]), 3)] if origin is not None else None
        r_ttl = max(1, int(ttl if ttl is not None else self.ripple_ttl))
        rad = float(radius if radius is not None else self.default_radius)
        with self._lock:
            ev = BusEvent(
                tick=self.tick,
                sender=sender,
                text=text,
                signal=signal,
                origin=orig,
                ttl=r_ttl,
                max_ttl=r_ttl,
                radius=rad,
                embedding=emb,
                meta=meta or {},
            )
            self._history.append(ev)
            if sender != "system" and signal != "<SILENCE>":
                self._ripples.append(ev)
                self.silent_since[sender] = 0
                self.silent_ticks = 0
            return ev

    def perceive_for(
        self,
        seat: str,
        listener_pos: tuple[float, float] | list[float] | np.ndarray,
    ) -> tuple[BusEvent | None, np.ndarray, tuple[float, float]]:
        """Return ``(strongest_heard_event, perceived_msg_vec, hear_dir_xy)`` for ``seat``.

        Combines all active ripples from OTHER seats within hearing radius, weighted
        by temporal decay ``ttl / max_ttl``. Returns zero vector & (0, 0) if silent.
        """
        lx, ly = float(listener_pos[0]), float(listener_pos[1])
        with self._lock:
            acc = np.zeros(self.msg_dim, dtype=np.float32)
            strongest: BusEvent | None = None
            best_w = 0.0
            best_dir = (0.0, 0.0)

            for r in self._ripples:
                if r.sender == seat or r.ttl <= 0:
                    continue
                if r.origin is not None:
                    dx = r.origin[0] - lx
                    dy = r.origin[1] - ly
                    dist = math.hypot(dx, dy)
                    if dist > r.radius:
                        continue
                    spatial_w = max(0.25, 1.0 - 0.65 * (dist / max(r.radius, 1e-5)))
                else:
                    dx = dy = dist = 0.0
                    spatial_w = 1.0

                decay_w = float(r.ttl) / max(1.0, float(r.max_ttl))
                w = decay_w * spatial_w
                vec = np.asarray(r.embedding, dtype=np.float32)
                if vec.shape[0] == self.msg_dim:
                    acc += w * vec
                if w >= best_w:
                    best_w = w
                    strongest = r
                    best_dir = (dx / dist, dy / dist) if dist > 1e-5 else (0.0, 0.0)

            norm = float(np.linalg.norm(acc))
            if norm > 1e-6:
                # Preserve decay amplitude in (0, 1] rather than re-amplifying faint echoes to 1.0
                scale = min(1.0, best_w) / norm
                acc = (acc * scale).astype(np.float32)
            return strongest, acc, best_dir

    def active_ripples(self) -> list[dict[str, Any]]:
        """Active visual ripples for canvas rendering (expanding faded rings)."""
        with self._lock:
            return [
                {
                    "sender": r.sender,
                    "signal": r.signal,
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
            # Decay lingering ripples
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
