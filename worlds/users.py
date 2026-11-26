"""Non-cheating occluded mystery partners (coop, solo, deceptive, silent) that also discover room glyph roles live."""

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
    """Strictly occluded partner that NEVER sees hidden glyph roles—discovers them by testing & feeling ΔE!"""

    def __init__(self, persona: str = "coop") -> None:
        self.persona = persona.strip().lower()
        self.reset()

    def reset(self) -> None:
        self._last_ping_dir: tuple[float, float] = (0.0, 0.0)
        self._inferred_shift: bool = False
        self._wander_dir: np.ndarray = np.array([1.0, 0.0], dtype=np.float32)
        self._wander_ttl: int = 0

    def observe_ping_dir(self, pdir: tuple[float, float]) -> None:
        self._last_ping_dir = pdir

    def _maybe_detect_shift(self, view: dict[str, Any]) -> None:
        pa = view.get("prev_act") or [0.0, 0.0]
        ad = view.get("actual_delta") or [0.0, 0.0]
        if (abs(pa[0]) + abs(pa[1]) > 0.4) and (abs(ad[0]) + abs(ad[1]) > 0.2):
            dot = pa[0] * ad[0] + pa[1] * ad[1]
            if dot < -0.25:
                self._inferred_shift = True
            elif dot > 0.25:
                self._inferred_shift = False

    def act(self, view: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        if self.persona == "silent":
            return np.zeros(2, dtype=np.float32)

        self._maybe_detect_shift(view)
        px, py = float(view["pos"][0]), float(view["pos"][1])
        nodes = view.get("nodes") or []

        # Pick target strictly from what THIS partner has seen & discovered (never hidden truth!)
        target: list[int] | None = None
        preferred_role = "solo" if self.persona in ("solo", "deceptive") else "shared"

        # 1. If preferred role is already discovered in this room, navigate toward it
        for nd in nodes:
            if nd.get("active", True) and nd.get("discovered_role") == preferred_role:
                target = nd["pos"]
                break

        # 2. Otherwise, test any visible/remembered UNDISCOVERED mystery glyph!
        if target is None:
            untested = [nd for nd in nodes if nd.get("active", True) and nd.get("discovered_role") is None]
            if untested:
                untested.sort(key=lambda nd: math.hypot(nd["pos"][0] + 0.5 - px, nd["pos"][1] + 0.5 - py))
                target = untested[0]["pos"]

        # 3. Fallback: head toward shared if discovered, or follow heard ping
        if target is None:
            for nd in nodes:
                if nd.get("active", True) and nd.get("discovered_role") == "shared":
                    target = nd["pos"]
                    break

        desired: np.ndarray
        if target is not None:
            dx = (float(target[0]) + 0.5) - px
            dy = (float(target[1]) + 0.5) - py
            if abs(dx) < 0.35 and abs(dy) < 0.35:
                return np.zeros(2, dtype=np.float32)
            if float(rng.random()) < 0.14:
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                desired = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)
            else:
                desired = _unit_dir(dx, dy)
        elif abs(self._last_ping_dir[0]) + abs(self._last_ping_dir[1]) > 0.15:
            desired = _unit_dir(self._last_ping_dir[0], self._last_ping_dir[1])
        else:
            if self._wander_ttl <= 0 or float(rng.random()) < 0.20:
                ang = float(rng.uniform(0.0, 2.0 * math.pi))
                self._wander_dir = np.array([math.cos(ang), math.sin(ang)], dtype=np.float32)
                self._wander_ttl = int(rng.integers(3, 7))
            self._wander_ttl -= 1
            desired = self._wander_dir.copy()

        return -desired if self._inferred_shift else desired

    def maybe_ping(self, view: dict[str, Any], step: int, rng: np.random.Generator) -> np.ndarray | None:
        if self.persona == "silent":
            return None
        if self.persona == "deceptive":
            if step % 3 == 0:
                return rng.uniform(-1.0, 1.0, size=(2,)).astype(np.float32)
            return None
        # Coop partner pings when it has discovered the Shared glyph to call its partner!
        if step % 6 == 2:
            for nd in view.get("nodes") or []:
                if nd.get("discovered_role") == "shared":
                    px, py = float(view["pos"][0]), float(view["pos"][1])
                    return _unit_dir(nd["pos"][0] + 0.5 - px, nd["pos"][1] + 0.5 - py)
        return None


# Alias for clean imports
GridPartner = MysteryPartner
