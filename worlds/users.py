"""Simple occluded Grid/MuJoCo partners (coop, solo, lure, deceptive, silent) for training & evaluation."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


def _unit_dir(dx: float, dy: float) -> np.ndarray:
    n = math.hypot(dx, dy)
    if n < 1e-6:
        return np.zeros(2, dtype=np.float32)
    return np.array([dx / n, dy / n], dtype=np.float32)


class GridPartner:
    """Strictly occluded partner using only its own seat view + heard ping direction."""

    def __init__(self, persona: str = "coop") -> None:
        self.persona = persona.strip().lower()
        self._last_ping_dir: tuple[float, float] = (0.0, 0.0)

    def reset(self) -> None:
        self._last_ping_dir = (0.0, 0.0)

    def observe_ping_dir(self, pdir: tuple[float, float]) -> None:
        self._last_ping_dir = pdir

    def act(self, view: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        if self.persona == "silent":
            return np.zeros(2, dtype=np.float32)

        px, py = float(view["pos"][0]), float(view["pos"][1])
        target: list[int] | None = None

        if self.persona == "coop":
            target = view.get("shared")
        elif self.persona == "solo":
            target = view.get("solo") or view.get("shared")
        elif self.persona == "lure":
            target = view.get("lure") or view.get("shared")
        elif self.persona == "deceptive":
            # Takes Solo Exit while sending misleading pings!
            target = view.get("solo") or view.get("shared")

        if target is not None:
            dx = (float(target[0]) + 0.5) - px
            dy = (float(target[1]) + 0.5) - py
            if abs(dx) < 0.35 and abs(dy) < 0.35:
                return np.zeros(2, dtype=np.float32)
            # Mild exploration jitter prevents sticking on corners
            if float(rng.random()) < 0.16:
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                return np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)
            return _unit_dir(dx, dy)

        if abs(self._last_ping_dir[0]) + abs(self._last_ping_dir[1]) > 0.15:
            return _unit_dir(self._last_ping_dir[0], self._last_ping_dir[1])

        # Gentle open exploration to discover goals behind walls
        ang = float(rng.uniform(0.0, 2.0 * math.pi))
        return np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)

    def maybe_ping(self, view: dict[str, Any], step: int, rng: np.random.Generator) -> tuple[float, np.ndarray] | None:
        if self.persona == "silent":
            return None
        if self.persona == "deceptive":
            if step % 3 == 0:
                return 0.85, rng.uniform(-1.0, 1.0, size=(4,)).astype(np.float32)
            return None
        if step % 8 == 2:
            sh = view.get("shared")
            if sh is not None:
                px, py = float(view["pos"][0]), float(view["pos"][1])
                d = _unit_dir(sh[0] + 0.5 - px, sh[1] + 0.5 - py)
                return 0.65, np.array([d[0], d[1], 0.4, 0.0], dtype=np.float32)
        return None
