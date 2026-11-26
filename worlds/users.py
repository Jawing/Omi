"""Scripted partners obeying strictly line-of-sight occluded views over stones, harmonic cores, eddies & warmth."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class FieldPartner:
    """Partially-observable partner (resonant, rival, deceptive, silent, flicker_seeker) with smooth stone navigation."""

    def __init__(self, persona: str = "resonant", noise: float = 0.10) -> None:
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
            return 0.85, rng.uniform(-1.0, 1.0, size=(4,)).astype(np.float32)
        if self.persona == "rival":
            if step % 5 != 2 and rng.random() > 0.20:
                return None
            return 0.72, np.array([-0.8, 0.4, -0.5, 0.2], dtype=np.float32)
        cores = view.get("cores") or []
        if cores and (step % 4 == 1 or rng.random() < 0.28):
            sp = np.asarray(view["self_pos"], dtype=np.float32)
            c0 = cores[0]
            d = np.array([float(c0["x"]) - float(sp[0]), float(c0["y"]) - float(sp[1])], dtype=np.float32)
            n = float(np.linalg.norm(d))
            u = d / max(n, 1e-5)
            return 0.72, np.array([float(u[0]), float(u[1]), 0.55, 0.25], dtype=np.float32)
        if step % 6 != 1 and rng.random() > 0.14:
            return None
        wd = view.get("warm_dir") or [0.0, 0.0]
        if abs(wd[0]) + abs(wd[1]) > 0.1:
            return 0.58, np.array([float(wd[0]), float(wd[1]), 0.45, 0.2], dtype=np.float32)
        ang = float(rng.uniform(-math.pi, math.pi))
        return 0.48, np.array([math.cos(ang), math.sin(ang), 0.3, -0.2], dtype=np.float32)

    def act(self, view: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        if not view.get("alive", True):
            return np.zeros(2, dtype=np.float32)
        sp = np.asarray(view["self_pos"], dtype=np.float32)
        mg = np.asarray(view.get("local_m_grad") or [0.0, 0.0], dtype=np.float32)
        wd = np.asarray(view.get("warm_dir") or [0.0, 0.0], dtype=np.float32)
        cores = view.get("cores") or []
        stones = view.get("stones") or []
        eddies = view.get("eddies") or []
        peers = view.get("peers") or {}

        if self.persona in ("flicker_seeker", "static_seeker"):
            if eddies:
                e0 = np.array([float(eddies[0]["x"]), float(eddies[0]["y"])], dtype=np.float32)
                vec = e0 - sp
                act = (vec / max(float(np.linalg.norm(vec)), 1e-5)) * 0.90
            elif peers:
                p0 = np.asarray(next(iter(peers.values()))["pos"], dtype=np.float32)
                vec = p0 - sp
                act = (vec / max(float(np.linalg.norm(vec)), 1e-5)) * 0.90
            else:
                self._wander_ang += float(rng.normal(0.0, 0.45))
                act = np.array([math.cos(self._wander_ang), math.sin(self._wander_ang)], dtype=np.float32) * 0.65
        elif self.persona == "rival":
            # Intercepts peers or steals warm basins!
            if peers and float(view.get("self_energy", 0.5)) > 0.30:
                p0 = np.asarray(next(iter(peers.values()))["pos"], dtype=np.float32)
                vec = p0 - sp
                n = float(np.linalg.norm(vec))
                act = (vec / max(n, 1e-5)) * (0.76 if n > 0.16 else 0.35)
            elif float(np.linalg.norm(wd)) > 0.1:
                act = wd * 0.68
            else:
                self._wander_ang += float(rng.normal(0.0, 0.45))
                act = np.array([math.cos(self._wander_ang), math.sin(self._wander_ang)], dtype=np.float32) * 0.58
        else:
            # Cooperative resonant partner: seeks excited/visible cores, responds to waves across shadow, harvests warmth
            if cores and float(view.get("self_energy", 0.5)) > 0.28:
                excited = [c for c in cores if float(c.get("excitation", 0.0)) > 0.08]
                chosen = excited[0] if excited else min(
                    cores, key=lambda c: math.hypot(float(c["x"]) - float(sp[0]), float(c["y"]) - float(sp[1]))
                )
                vec = np.array([float(chosen["x"]) - float(sp[0]), float(chosen["y"]) - float(sp[1])], dtype=np.float32)
                n = float(np.linalg.norm(vec))
                act = (vec / max(n, 1e-5)) * min(0.82, max(0.30, n * 2.0))
            elif float(np.linalg.norm(self._last_field_dir)) > 0.1:
                act = self._last_field_dir * 0.72
            elif float(np.linalg.norm(self._last_peer_dir)) > 0.1:
                act = self._last_peer_dir * 0.68
            elif float(np.linalg.norm(mg)) > 0.05:
                act = (mg / float(np.linalg.norm(mg))) * 0.65 + wd * 0.22
            elif float(np.linalg.norm(wd)) > 0.1:
                act = wd * 0.62
            else:
                self._wander_ang += float(rng.normal(0.0, 0.45))
                act = np.array([math.cos(self._wander_ang), math.sin(self._wander_ang)], dtype=np.float32) * 0.52

            # Smooth eddy & peer separation
            for ed in eddies:
                if float(ed.get("calm", 0.0)) < 0.6:
                    diff = sp - np.array([float(ed["x"]), float(ed["y"])], dtype=np.float32)
                    d = float(np.linalg.norm(diff))
                    pad = float(ed["r"]) + 0.18
                    if 1e-4 < d < pad:
                        act = act + (diff / d) * ((pad - d) / 0.18) * 1.1
            for pv in peers.values():
                diff = sp - np.asarray(pv["pos"], dtype=np.float32)
                d = float(np.linalg.norm(diff))
                if 1e-4 < d < 0.24:
                    act = act + (diff / d) * ((0.24 - d) * 2.2)

        # Tangential sliding around solid stone obstacles so partners never stall on stones!
        for st in stones:
            diff = sp - np.array([float(st["x"]), float(st["y"])], dtype=np.float32)
            d = float(np.linalg.norm(diff))
            pad = float(st["r"]) + 0.18
            if 1e-4 < d < pad:
                push = (pad - d) / 0.18
                rx, ry = float(diff[0] / d), float(diff[1] / d)
                tx, ty = -ry, rx
                side = 1.0 if (float(act[0]) * tx + float(act[1]) * ty) >= 0.0 else -1.0
                act = act + np.array([rx * push * 0.9 + tx * side * push * 0.6, ry * push * 0.9 + ty * side * push * 0.6], dtype=np.float32)

        act = act + rng.normal(0.0, self.noise, size=(2,)).astype(np.float32)
        return np.clip(act, -1.0, 1.0).astype(np.float32)


ScriptedPartner = FieldPartner
