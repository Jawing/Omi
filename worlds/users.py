"""Non-cheating occluded partners (coop, rival, deceptive, silent) for Omi 7.0 co-op & adversarial play."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _unit_dir(dx: float, dy: float) -> np.ndarray:
    n = math.hypot(dx, dy)
    if n < 1e-6:
        return np.zeros(2, dtype=np.float32)
    return np.array([dx / n, dy / n], dtype=np.float32)


class MysteryPartner:
    """Strictly occluded partner supporting both cooperative (joint/share/echo) and adversarial (rival/bluff/siphon) play."""

    def __init__(self, persona: str = "coop") -> None:
        self.persona = persona.strip().lower()
        self.reset()

    def reset(self) -> None:
        self._last_ping_dir: tuple[float, float] = (0.0, 0.0)
        self._last_heard_tone: np.ndarray | None = None
        self._wander_dir: np.ndarray = np.array([1.0, 0.0], dtype=np.float32)
        self._wander_ttl: int = 0

    def observe_ping(self, pdir: tuple[float, float], tone: list[float] | None = None) -> None:
        self._last_ping_dir = pdir
        if tone is not None and len(tone) >= 2:
            self._last_heard_tone = np.asarray(tone[:2], dtype=np.float32)

    def observe_ping_dir(self, pdir: tuple[float, float]) -> None:
        self._last_ping_dir = pdir

    def act(self, view: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        if self.persona == "silent":
            return np.zeros(2, dtype=np.float32)

        px, py = float(view["pos"][0]), float(view["pos"][1])
        nodes = view.get("nodes") or []
        peers = view.get("peers") or {}

        # Adversarial Rival: selfishly holds ON the Well to drain it OR pushes/siphons any visible peer!
        if self.persona in ("rival", "deceptive"):
            if self.persona == "rival" and peers:
                nearest = min(peers.values(), key=lambda p: math.hypot(p["pos"][0] - px, p["pos"][1] - py))
                return _unit_dir(nearest["pos"][0] - px, nearest["pos"][1] - py)
            for nd in nodes:
                if nd.get("active", True) and nd.get("role", nd.get("discovered_role")) == "well":
                    dx, dy = (nd["pos"][0] + 0.5) - px, (nd["pos"][1] + 0.5) - py
                    return np.zeros(2, dtype=np.float32) if (abs(dx) < 0.35 and abs(dy) < 0.35) else _unit_dir(dx, dy)

        # Cooperative Partner: find unified Energy Well, wait beside it & pulse across walls for partner!
        target: list[int] | None = None
        for nd in nodes:
            if nd.get("active", True) and nd.get("role", nd.get("discovered_role")) == "well":
                target = nd["pos"]
                break
        if target is None:
            for nd in nodes:
                if nd.get("active", True) and nd.get("role", nd.get("discovered_role")) == "latch":
                    target = nd["pos"]
                    break

        if target is not None:
            dx = (float(target[0]) + 0.5) - px
            dy = (float(target[1]) + 0.5) - py
            if abs(dx) < 0.85 and abs(dy) < 0.85:
                return np.zeros(2, dtype=np.float32)
            if float(rng.random()) < 0.12:
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                return np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)
            return _unit_dir(dx, dy)

        if abs(self._last_ping_dir[0]) + abs(self._last_ping_dir[1]) > 0.15:
            return _unit_dir(self._last_ping_dir[0], self._last_ping_dir[1])

        if self._wander_ttl <= 0 or float(rng.random()) < 0.18:
            ang = float(rng.uniform(0.0, 2.0 * math.pi))
            self._wander_dir = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)
            self._wander_ttl = int(rng.integers(3, 7))
        self._wander_ttl -= 1
        return self._wander_dir.copy()

    def maybe_ping(self, view: dict[str, Any], step: int, rng: np.random.Generator) -> np.ndarray | None:
        if self.persona == "silent":
            return None
        if self.persona in ("deceptive", "rival"):
            if step % 4 == 0:
                return rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
            return None
        # Cooperative partner emits a clear full-reach call across walls when waiting by the Energy Well
        if step % 5 == 2:
            for nd in view.get("nodes") or []:
                if nd.get("role", nd.get("discovered_role")) == "well":
                    return np.array([0.85, 0.45], dtype=np.float32)
        return None


GridPartner = MysteryPartner
