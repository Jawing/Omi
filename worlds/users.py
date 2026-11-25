"""Scripted continuous-field ecological partners obeying strict location-bound views (resonant, deceptive, silent, static)."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class FieldPartner:
    """Partially-observable scripted partner moving & emitting unlabeled continuous waves for ablations & coexistence."""

    def __init__(self, persona: str = "resonant", noise: float = 0.14) -> None:
        self.persona = persona
        self.noise = float(noise)
        self._last_hear_dir = np.zeros(2, dtype=np.float32)
        self._wander_ang: float = 0.0

    def reset(self) -> None:
        self._last_hear_dir = np.zeros(2, dtype=np.float32)
        self._wander_ang = 0.0

    def observe_wave_dir(self, hear_dir: tuple[float, float]) -> None:
        if abs(hear_dir[0]) > 1e-4 or abs(hear_dir[1]) > 1e-4:
            self._last_hear_dir = np.asarray(hear_dir, dtype=np.float32)

    def maybe_wave(self, view: dict[str, Any], step: int, rng: np.random.Generator) -> tuple[float, np.ndarray] | None:
        if self.persona == "silent":
            return None
        if step % 5 != 1 and rng.random() > 0.18:
            return None
        sp = np.asarray(view["self_pos"], dtype=np.float32)
        wells = view.get("wells") or []
        cues = view.get("horizon_cues") or []
        if self.persona == "deceptive":
            w = rng.uniform(-1.0, 1.0, size=(4,)).astype(np.float32)
            return 0.88, w
        if wells:
            wpos = np.asarray(wells[0]["pos"], dtype=np.float32)
            diff = wpos - sp
            n = float(np.linalg.norm(diff))
            u = diff / max(n, 1e-5)
            return 0.78, np.array([float(u[0]), float(u[1]), 0.65, 0.3], dtype=np.float32)
        if cues:
            d = cues[0]["dir"]
            return 0.72, np.array([float(d[0]), float(d[1]), 0.45, 0.2], dtype=np.float32)
        ang = float(rng.uniform(-math.pi, math.pi))
        return 0.45, np.array([math.cos(ang), math.sin(ang), 0.0, 0.0], dtype=np.float32)

    def act(self, view: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        sp = np.asarray(view["self_pos"], dtype=np.float32)
        wells = view.get("wells") or []
        cues = view.get("horizon_cues") or []
        motes = view.get("motes") or []
        statics = view.get("statics") or []

        target: np.ndarray | None = None
        if self.persona == "static_seeker" and statics:
            target = np.asarray(statics[0][:2], dtype=np.float32)
        elif self.persona == "resonant" and wells:
            warm = [w for w in wells if w["warmth"] > 0]
            chosen = warm[0] if warm else min(wells, key=lambda w: float(np.linalg.norm(np.asarray(w["pos"]) - sp)))
            target = np.asarray(chosen["pos"], dtype=np.float32)
        elif motes:
            target = min((np.asarray(m, dtype=np.float32) for m in motes), key=lambda m: float(np.linalg.norm(m - sp)))

        if target is not None:
            vec = target - sp
            n = float(np.linalg.norm(vec))
            act = (vec / max(n, 1e-5)) * min(1.0, max(0.35, n * 2.0))
        elif self.persona == "resonant" and cues:
            act = np.asarray(cues[0]["dir"], dtype=np.float32) * 0.85
        elif float(np.linalg.norm(self._last_hear_dir)) > 0.1 and self.persona == "resonant":
            act = self._last_hear_dir * 0.75
        else:
            self._wander_ang += float(rng.normal(0.0, 0.55))
            act = np.array([math.cos(self._wander_ang), math.sin(self._wander_ang)], dtype=np.float32) * 0.65

        act = act + rng.normal(0.0, self.noise, size=(2,)).astype(np.float32)
        return np.clip(act, -1.0, 1.0).astype(np.float32)


ScriptedPartner = FieldPartner
