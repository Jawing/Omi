"""Scripted continuous-field partners obeying strictly location-bound views over the Omi 3.0 wave-energy continuum."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class FieldPartner:
    """Partially-observable ecological partner (resonant, deceptive, silent, flicker_seeker) on the continuous medium."""

    def __init__(self, persona: str = "resonant", noise: float = 0.12) -> None:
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
            w = rng.uniform(-1.0, 1.0, size=(4,)).astype(np.float32)
            return 0.85, w
        if step % 6 != 1 and rng.random() > 0.14:
            return None
        wd = view.get("warm_dir") or [0.0, 0.0]
        if abs(wd[0]) + abs(wd[1]) > 0.1:
            return 0.62, np.array([float(wd[0]), float(wd[1]), 0.45, 0.2], dtype=np.float32)
        ang = float(rng.uniform(-math.pi, math.pi))
        return 0.46, np.array([math.cos(ang), math.sin(ang), 0.3, -0.2], dtype=np.float32)

    def act(self, view: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        if not view.get("alive", True):
            return np.zeros(2, dtype=np.float32)
        sp = np.asarray(view["self_pos"], dtype=np.float32)
        mg = np.asarray(view.get("local_m_grad") or [0.0, 0.0], dtype=np.float32)
        wd = np.asarray(view.get("warm_dir") or [0.0, 0.0], dtype=np.float32)
        peers = view.get("peers") or {}

        if self.persona in ("flicker_seeker", "static_seeker"):
            # Chases peer contact & local wave slopes for high-frequency churn
            if peers:
                p0 = np.asarray(next(iter(peers.values()))["pos"], dtype=np.float32)
                vec = p0 - sp
                n = float(np.linalg.norm(vec))
                act = (vec / max(n, 1e-5)) * 0.92
            else:
                ug = np.asarray(view.get("local_u_grad") or [0.0, 0.0], dtype=np.float32)
                nu = float(np.linalg.norm(ug))
                act = (ug / max(nu, 1e-5)) * 0.85 if nu > 1e-3 else np.array([math.cos(self._wander_ang), math.sin(self._wander_ang)], dtype=np.float32) * 0.65
        else:
            # Glide gently up local conserved warmth gradient while respecting peer personal space
            nm = float(np.linalg.norm(mg))
            if nm > 0.05:
                act = (mg / nm) * 0.68 + wd * 0.25
            elif float(np.linalg.norm(wd)) > 0.1:
                act = wd * 0.62
            elif self.persona == "resonant" and float(np.linalg.norm(self._last_field_dir)) > 0.1:
                act = self._last_field_dir * 0.62
            elif self.persona == "resonant" and float(np.linalg.norm(self._last_peer_dir)) > 0.1:
                act = self._last_peer_dir * 0.55
            else:
                self._wander_ang += float(rng.normal(0.0, 0.45))
                act = np.array([math.cos(self._wander_ang), math.sin(self._wander_ang)], dtype=np.float32) * 0.50

            # Soft peer separation so resonant partners avoid wasteful collision dissipation
            for pv in peers.values():
                diff = sp - np.asarray(pv["pos"], dtype=np.float32)
                d = float(np.linalg.norm(diff))
                if 1e-4 < d < 0.26:
                    act = act + (diff / d) * ((0.26 - d) * 2.2)

        act = act + rng.normal(0.0, self.noise, size=(2,)).astype(np.float32)
        return np.clip(act, -1.0, 1.0).astype(np.float32)


ScriptedPartner = FieldPartner
