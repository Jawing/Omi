"""Shared asynchronous/synchronous multimodal communication bus."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import threading
import time
from typing import Any

import numpy as np


@dataclass
class BusEvent:
    """Single message or signal published on the shared communication channel."""

    tick: int
    sender: str  # "user" | "omi" | "system"
    text: str
    signal: str = "<MESSAGE>"  # proto-signal tag or "<SILENCE>" / "<MESSAGE>"
    embedding: list[float] = field(default_factory=list)
    ts: float = field(default_factory=lambda: round(time.time(), 4))
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        # Keep serialized transcript compact (embedding stays inspectable in debug events)
        d.pop("embedding", None)
        return d


class SharedBus:
    """Thread-safe shared communication bus supporting both sync and async ticks.

    Humans can push messages onto the bus at any instant without waiting for a
    spatial turn; on each tick, Omi perceives the latest unread peer message
    through its learnable input gate ``g_t in [0, 1]`` (or a zero silence vector
    if nobody spoke since the last tick).
    """

    def __init__(self, msg_dim: int = 24, max_history: int = 120) -> None:
        self.msg_dim = int(msg_dim)
        self._lock = threading.Lock()
        self._history: deque[BusEvent] = deque(maxlen=max_history)
        self._inbox_for_omi: deque[BusEvent] = deque(maxlen=32)
        self.tick: int = 0
        self.silent_ticks: int = 0

    def reset(self) -> None:
        with self._lock:
            self._history.clear()
            self._inbox_for_omi.clear()
            self.tick = 0
            self.silent_ticks = 0

    def publish(
        self,
        *,
        sender: str,
        text: str,
        signal: str = "<MESSAGE>",
        embedding: np.ndarray | list[float] | None = None,
        meta: dict[str, Any] | None = None,
    ) -> BusEvent:
        emb = (
            np.asarray(embedding, dtype=np.float32).tolist()
            if embedding is not None
            else [0.0] * self.msg_dim
        )
        with self._lock:
            ev = BusEvent(
                tick=self.tick,
                sender=sender,
                text=text,
                signal=signal,
                embedding=emb,
                meta=meta or {},
            )
            self._history.append(ev)
            if sender == "user":
                self._inbox_for_omi.append(ev)
            if signal != "<SILENCE>" and sender != "system":
                self.silent_ticks = 0
            return ev

    def consume_for_omi(self) -> tuple[BusEvent | None, np.ndarray]:
        """Pop the newest pending user message (or return zero silence vector)."""
        with self._lock:
            if not self._inbox_for_omi:
                return None, np.zeros(self.msg_dim, dtype=np.float32)
            # Drain to newest message while preserving full history on bus
            latest = self._inbox_for_omi[-1]
            self._inbox_for_omi.clear()
            vec = np.asarray(latest.embedding, dtype=np.float32)
            if vec.shape[0] != self.msg_dim:
                padded = np.zeros(self.msg_dim, dtype=np.float32)
                n = min(self.msg_dim, vec.shape[0])
                padded[:n] = vec[:n]
                vec = padded
            return latest, vec

    def advance_tick(self, any_speech: bool) -> int:
        with self._lock:
            self.tick += 1
            if any_speech:
                self.silent_ticks = 0
            else:
                self.silent_ticks += 1
            return self.tick

    def recent(self, n: int = 40) -> list[dict[str, Any]]:
        with self._lock:
            return [e.to_dict() for e in list(self._history)[-n:]]
