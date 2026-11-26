"""Scripted partners obeying strictly line-of-sight occluded views over stones, warmth & peers."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class FieldPartner:
    """Partially-observable partner (resonant, rival, deceptive, silent) with smooth stone navigation."""

    def __init__(self, persona: str = "resonant", noise: float = 0.08) -> None:
        self.persona = persona
        self.noise = float(noise)
        self._last_peer_dir = np.zeros(2, dtype=np.float32)
        self._last_field_dir = np.zeros(2, dtype=np.float32)
        self._wander_ang: float = 0.0

    def reset(self) -> None:
        self._last_peer_dir = np.zeros(2, dtype=np.float32)
        self._last_field_dir = np.zeros(2, dtype=np.float32)
        self._wander_ang = 0.0

    def observe_wave_dir(
        self,
        peer_dir: tuple[float, float],
        field_dir: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        if abs(peer_dir[0]) > 1e-4 or abs(peer_dir[1]) > 1e-4:
            self._last_peer_dir = np.asarray(peer_dir, dtype=np.float32)
        if abs(field_dir[0]) > 1e-4 or abs(field_dir[1]) > 1e-4:
            self._last_field_dir = np.asarray(field_dir, dtype=np.float32)

    def maybe_wave(self, view: dict[str, Any], step: int, rng: np.random.Generator) -> tuple[float, np.ndarray] | None:
        if not view.get("alive", True) or self.persona == "silent":
            return None
        if self.persona == "deceptive":
            if step % 3 != 1 and rng.random() > 0.35:
                return None
            return 0.82, rng.uniform(-1.0, 1.0, size=(4,)).astype(np.float32)
        if self.persona == "rival":
            if step % 7 != 3 and rng.random() > 0.14:
                return None
            return 0.65, np.array([-0.7, 0.4, -0.4, 0.2], dtype=np.float32)
        if step % 8 != 1 and rng.random() > 0.12:
            return None
        wd = view.get("warm_dir") or [0.0, 0.0]
        if abs(wd[0]) + abs(wd[1]) > 0.1:
            return 0.56, np.array([float(wd[0]), float(wd[1]), 0.4, 0.15], dtype=np.float32)
        ang = float(rng.uniform(-math.pi, math.pi))
        return 0.46, np.array([math.cos(ang), math.sin(ang), 0.25, -0.15], dtype=np.float32)

    def act(self, view: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        if not view.get("alive", True):
            return np.zeros(2, dtype=np.float32)
        sp = np.asarray(view["self_pos"], dtype=np.float32)
        wd = np.asarray(view.get("warm_dir") or [0.0, 0.0], dtype=np.float32)
        stones = view.get("stones") or []
        peers = view.get("peers") or {}

        if self.persona == "rival":
            if peers and float(view.get("self_energy", 0.5)) > 0.28:
                p0 = np.asarray(next(iter(peers.values()))["pos"], dtype=np.float32)
                vec = p0 - sp
                act = (vec / max(float(np.linalg.norm(vec)), 1e-5)) * 0.85
            elif float(np.linalg.norm(wd)) > 0.1:
                act = wd * 0.78
            else:
                self._wander_ang += float(rng.normal(0.0, 0.35))
                act = np.array([math.cos(self._wander_ang), math.sin(self._wander_ang)], dtype=np.float32) * 0.55
        elif self.persona == "deceptive":
            self._wander_ang += float(rng.normal(0.0, 0.55))
            act = wd * 0.55 + np.array([math.cos(self._wander_ang), math.sin(self._wander_ang)], dtype=np.float32) * 0.50
        elif self.persona == "silent":
            act = wd * 0.65
        else:
            # Resonant partner: glides smoothly toward local warmth, responds to arriving ripples, yields on closeness
            act = wd * 0.72 + self._last_peer_dir * 0.24
            if peers:
                p0 = np.asarray(next(iter(peers.values()))["pos"], dtype=np.float32)
                vec = p0 - sp
                d = float(np.linalg.norm(vec))
                if d < 0.22 and d > 1e-4:
                    act -= (vec / d) * 0.55
            if float(np.linalg.norm(act)) < 0.15:
                self._wander_ang += float(rng.normal(0.0, 0.35))
                act = np.array([math.cos(self._wander_ang), math.sin(self._wander_ang)], dtype=np.float32) * 0.45

        # Smooth tangential sliding around visible solid stones
        for st in stones:
            sv = sp - np.array([float(st["x"]), float(st["y"])], dtype=np.float32)
            d = float(np.linalg.norm(sv))
            gap = d - float(st["r"]) - 0.068
            if gap < 0.20 and d > 1e-5:
                n = sv / d
                tang = np.array([-n[1], n[0]], dtype=np.float32)
                if float(np.dot(tang, act)) < 0.0:
                    tang = -tang
                act = act + n * (1.0 - max(0.0, gap) / 0.20) * 0.85 + tang * 0.35

        # Gentle wall repulsion
        for ax in (0, 1):
            if sp[ax] < -0.78:
                act[ax] += 0.45
            elif sp[ax] > 0.78:
                act[ax] -= 0.45

        act = act + rng.normal(0.0, self.noise, size=(2,)).astype(np.float32)
        n = float(np.linalg.norm(act))
        if n > 1.0:
            act = act / n
        return np.clip(act, -1.0, 1.0).astype(np.float32)


ScriptedPartner = FieldPartner
