"""Scripted continuous-field partners obeying strictly local views & generalized Form continuum."""

from __future__ import annotations

import math
from typing import Any

import numpy as np


class FieldPartner:
    """Partially-observable ecological partner (resonant, deceptive, silent, flicker_seeker) over generalized Forms."""

    def __init__(self, persona: str = "resonant", noise: float = 0.14) -> None:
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
        if step % 5 != 1 and rng.random() > 0.18:
            return None
        forms = view.get("forms") or []
        cues = view.get("horizon_cues") or []
        if self.persona == "deceptive":
            w = rng.uniform(-1.0, 1.0, size=(4,)).astype(np.float32)
            return 0.85, w
        # Harmonically tune to any visible bound harmonic core!
        harmonic_forms = [f for f in forms if 0.28 <= float(f["binding"]) < 0.78 and float(f["coherence"]) >= 0.0]
        if harmonic_forms:
            f0 = harmonic_forms[0]
            hvec = np.asarray(f0.get("harmonic", [1.0, 0.0, 0.5, 0.0]), dtype=np.float32)
            return 0.74, hvec
        if cues:
            d = cues[0]["dir"]
            return 0.68, np.array([float(d[0]), float(d[1]), 0.45, 0.2], dtype=np.float32)
        # Soft echolocation ping into fog
        ang = float(rng.uniform(-math.pi, math.pi))
        return 0.48, np.array([math.cos(ang), math.sin(ang), 0.3, -0.2], dtype=np.float32)

    def act(self, view: dict[str, Any], rng: np.random.Generator) -> np.ndarray:
        if not view.get("alive", True):
            return np.zeros(2, dtype=np.float32)
        sp = np.asarray(view["self_pos"], dtype=np.float32)
        forms = view.get("forms") or []
        cues = view.get("horizon_cues") or []

        harmonic_forms = [f for f in forms if 0.28 <= float(f["binding"]) < 0.78 and float(f["coherence"]) >= 0.0]
        open_forms = [f for f in forms if float(f["binding"]) < 0.28 and float(f["coherence"]) >= 0.0]
        turb_forms = [f for f in forms if float(f["coherence"]) < 0.0]

        target: np.ndarray | None = None
        if self.persona in ("flicker_seeker", "static_seeker") and turb_forms:
            target = np.asarray(turb_forms[0]["pos"], dtype=np.float32)
        elif self.persona == "resonant" and harmonic_forms:
            excited = [f for f in harmonic_forms if float(f.get("excitation", 0.0)) > 0.1]
            chosen = excited[0] if excited else min(
                harmonic_forms, key=lambda f: float(np.linalg.norm(np.asarray(f["pos"]) - sp))
            )
            target = np.asarray(chosen["pos"], dtype=np.float32)
        elif open_forms:
            chosen = min(open_forms, key=lambda f: float(np.linalg.norm(np.asarray(f["pos"]) - sp)))
            target = np.asarray(chosen["pos"], dtype=np.float32)

        if target is not None:
            vec = target - sp
            n = float(np.linalg.norm(vec))
            act = (vec / max(n, 1e-5)) * min(1.0, max(0.35, n * 2.0))
        elif self.persona == "resonant" and cues:
            act = np.asarray(cues[0]["dir"], dtype=np.float32) * 0.85
        elif self.persona == "resonant" and float(np.linalg.norm(self._last_field_dir)) > 0.1:
            act = self._last_field_dir * 0.80
        elif self.persona == "resonant" and float(np.linalg.norm(self._last_peer_dir)) > 0.1:
            act = self._last_peer_dir * 0.72
        else:
            self._wander_ang += float(rng.normal(0.0, 0.55))
            act = np.array([math.cos(self._wander_ang), math.sin(self._wander_ang)], dtype=np.float32) * 0.65

        act = act + rng.normal(0.0, self.noise, size=(2,)).astype(np.float32)
        return np.clip(act, -1.0, 1.0).astype(np.float32)


ScriptedPartner = FieldPartner
