"""Bidirectional synchronous/asynchronous SharedBus between Seat A and Seat B."""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass, field
import threading
import time
from typing import Any

import numpy as np


@dataclass
class BusEvent:
    """Single message or signal published on the shared bidirectional channel."""

    tick: int
    sender: str  # "A" | "B" | "system"
    text: str
    signal: str = "<MESSAGE>"
    embedding: list[float] = field(default_factory=list)
    ts: float = field(default_factory=lambda: round(time.time(), 4))
    meta: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.pop("embedding", None)
        return d


class SharedBus:
    """Thread-safe bidirectional communication bus between symmetric seats A and B.

    - Messages from Seat A are queued into Seat B's inbox (and vice versa).
    - Humans or agents can publish asynchronously at any instant; on each tick,
      each seat consumes the latest unread message from its partner through its
      own learnable continuous input gate ``g_t in (0, 1)``.
    """

    def __init__(self, msg_dim: int = 24, max_history: int = 160) -> None:
        self.msg_dim = int(msg_dim)
        self._lock = threading.Lock()
        self._history: deque[BusEvent] = deque(maxlen=max_history)
        self._inbox: dict[str, deque[BusEvent]] = {
            "A": deque(maxlen=32),
            "B": deque(maxlen=32),
        }
        self.tick: int = 0
        self.silent_ticks: int = 0
        self.silent_since: dict[str, int] = {"A": 0, "B": 0}

    def reset(self) -> None:
        with self._lock:
            self._history.clear()
            self._inbox["A"].clear()
            self._inbox["B"].clear()
            self.tick = 0
            self.silent_ticks = 0
            self.silent_since = {"A": 0, "B": 0}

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
            if sender == "A":
                self._inbox["B"].append(ev)
                if signal != "<SILENCE>":
                    self.silent_since["A"] = 0
                    self.silent_ticks = 0
            elif sender == "B":
                self._inbox["A"].append(ev)
                if signal != "<SILENCE>":
                    self.silent_since["B"] = 0
                    self.silent_ticks = 0
            return ev

    def consume_for(self, seat: str) -> tuple[BusEvent | None, np.ndarray]:
        """Pop the newest unread partner message for ``seat`` ('A' or 'B')."""
        if seat not in self._inbox:
            raise ValueError(f"Unknown seat '{seat}'; expected 'A' or 'B'.")
        with self._lock:
            q = self._inbox[seat]
            if not q:
                return None, np.zeros(self.msg_dim, dtype=np.float32)
            latest = q[-1]
            q.clear()
            vec = np.asarray(latest.embedding, dtype=np.float32)
            if vec.shape[0] != self.msg_dim:
                padded = np.zeros(self.msg_dim, dtype=np.float32)
                n = min(self.msg_dim, vec.shape[0])
                padded[:n] = vec[:n]
                vec = padded
            return latest, vec

    def advance_tick(self, *, spoke_a: bool = False, spoke_b: bool = False) -> int:
        with self._lock:
            self.tick += 1
            self.silent_since["A"] = 0 if spoke_a else self.silent_since["A"] + 1
            self.silent_since["B"] = 0 if spoke_b else self.silent_since["B"] + 1
            if spoke_a or spoke_b:
                self.silent_ticks = 0
            else:
                self.silent_ticks += 1
            return self.tick

    def recent(self, n: int = 40) -> list[dict[str, Any]]:
        with self._lock:
            return [e.to_dict() for e in list(self._history)[-n:]]
