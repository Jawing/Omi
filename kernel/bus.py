"""Compact Auditory Ping Bus for Omi 6.0: zero dead channels, 4D heard signal [dx, dy, tone_0, tone_1] across walls."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import math
import threading
import time
from typing import Any

import numpy as np


@dataclass
class PingEvent:
    """Single unlabeled acoustic ping traveling past walls with compact 2D tone."""

    tick: int
    sender: str
    tone: list[float] = field(default_factory=lambda: [0.0, 0.0])
    origin: list[float] = field(default_factory=lambda: [0.0, 0.0])
    ttl: int = 7
    max_ttl: int = 7
    radius: float = 2.6
    note: str = ""
    ts: float = field(default_factory=lambda: round(time.time(), 4))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# Clean alias for backwards compatibility
WaveEvent = PingEvent


class SharedField:
    """Thread-safe compact ping medium: every heard peer ping projects cleanly to 4 dims [dx, dy, tone_0, tone_1].

    Zero unused slots, zero predefined vocabulary: agents learn when to stay silent (free) vs. spend a small
    vitality cost to send a 2D tone across occluding walls.
    """

    def __init__(
        self,
        tone_dim: int = 2,
        seats: tuple[str, ...] = ("A", "B", "C"),
        ripple_ttl: int = 7,
        r_min: float = 0.85,
        r_max: float = 2.80,
        max_history: int = 100,
    ) -> None:
        self.tone_dim = int(tone_dim)
        self.msg_dim = 2 + self.tone_dim  # [ping_dx, ping_dy, tone_0, tone_1] = 4 dims
        self.seats = tuple(seats)
        self.ripple_ttl = max(1, int(ripple_ttl))
        self.r_min = float(r_min)
        self.r_max = float(r_max)
        self._lock = threading.Lock()
        self._history: deque[PingEvent] = deque(maxlen=max_history)
        self._pings: list[PingEvent] = []
        self.tick: int = 0
        self.silent_since: dict[str, int] = {s: 0 for s in self.seats}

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
            self._pings.clear()
            self.tick = 0
            self.silent_since = {s: 0 for s in self.seats}

    def emit(
        self,
        *,
        sender: str,
        tone: list[float] | tuple[float, ...] | np.ndarray | None = None,
        origin: list[float] | tuple[float, float] | np.ndarray | None = None,
        radius: float | None = None,
        note: str = "",
    ) -> PingEvent:
        with self._lock:
            arr = np.zeros(self.tone_dim, dtype=np.float32)
            if tone is not None:
                raw = np.asarray(tone, dtype=np.float32).reshape(-1)
                n = min(self.tone_dim, raw.size)
                arr[:n] = np.clip(raw[:n], -1.0, 1.0)
            orig = [0.0, 0.0] if origin is None else [float(origin[0]), float(origin[1])]
            ev = PingEvent(
                tick=self.tick,
                sender=str(sender),
                tone=[round(float(x), 4) for x in arr.tolist()],
                origin=[round(orig[0], 4), round(orig[1], 4)],
                ttl=self.ripple_ttl,
                max_ttl=self.ripple_ttl,
                radius=float(radius if radius is not None else self.r_max),
                note=str(note),
            )
            self._pings.append(ev)
            self._history.append(ev)
            return ev

    def perceive_for(
        self,
        seat: str,
        listener_pos: list[float] | tuple[float, float] | np.ndarray,
    ) -> tuple[PingEvent | None, np.ndarray, tuple[float, float]]:
        """Return (nearest_heard_ping, compact_4d_msg, ping_unit_dir) for listener seat."""
        with self._lock:
            lx, ly = float(listener_pos[0]), float(listener_pos[1])
            best_ev: PingEvent | None = None
            best_score = -1.0
            best_dir = (0.0, 0.0)

            for ev in self._pings:
                if ev.sender == seat or ev.ttl <= 0:
                    continue
                dx = ev.origin[0] - lx
                dy = ev.origin[1] - ly
                dist = math.hypot(dx, dy)
                if dist > ev.radius:
                    continue
                fresh = ev.ttl / max(1.0, float(ev.max_ttl))
                score = fresh / (0.25 + dist)
                if score > best_score:
                    best_score = score
                    best_ev = ev
                    if dist > 1e-5:
                        best_dir = (dx / dist, dy / dist)
                    else:
                        best_dir = (0.0, 0.0)

            msg = np.zeros(self.msg_dim, dtype=np.float32)
            if best_ev is not None:
                fresh = float(best_ev.ttl) / max(1.0, float(best_ev.max_ttl))
                msg[0] = float(np.clip(best_dir[0] * fresh, -1.0, 1.0))
                msg[1] = float(np.clip(best_dir[1] * fresh, -1.0, 1.0))
                for k in range(self.tone_dim):
                    msg[2 + k] = float(np.clip(best_ev.tone[k] * fresh, -1.0, 1.0))
            return best_ev, msg, best_dir

    def advance_tick(self, *, emitted_seats: set[str] | None = None) -> None:
        with self._lock:
            em = emitted_seats or set()
            self.tick += 1
            for s in self.seats:
                if s in em:
                    self.silent_since[s] = 0
                else:
                    self.silent_since[s] = self.silent_since.get(s, 0) + 1
            alive: list[PingEvent] = []
            for ev in self._pings:
                ev.ttl -= 1
                if ev.ttl > 0:
                    alive.append(ev)
            self._pings = alive

    def active_waves(self) -> list[dict[str, Any]]:
        with self._lock:
            out: list[dict[str, Any]] = []
            for ev in self._pings:
                d = ev.to_dict()
                d["age"] = ev.max_ttl - ev.ttl
                out.append(d)
            return out

    def recent(self, n: int = 8) -> list[dict[str, Any]]:
        with self._lock:
            return [ev.to_dict() for ev in list(self._history)[-n:]]
