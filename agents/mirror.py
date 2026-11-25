"""Open text-to-wave projection & Time-Symmetric Attractor + Relational Permeability Mirror."""

from __future__ import annotations

from collections import deque
import hashlib
import math
from typing import Any

import numpy as np


def project_text_to_wave(text: str, wave_dim: int = 4) -> tuple[np.ndarray, float]:
    """Deterministically project ANY arbitrary text into the exact same continuous wave space ``[-1, 1]^4``.

    Zero English keyword hacks: every unique text simply excites a consistent harmonic signature
    and intensity proportional to expressive length, indistinguishable in format from neural waves.
    """
    clean = (text or "").strip()
    if not clean:
        return np.zeros(wave_dim, dtype=np.float32), 0.0
    digest = hashlib.blake2b(clean.encode("utf-8"), digest_size=16).digest()
    vals = []
    for i in range(wave_dim):
        u16 = int.from_bytes(digest[i * 2 : i * 2 + 2], "big")
        vals.append((u16 / 32767.5) - 1.0)
    w = np.asarray(vals, dtype=np.float32)
    p_norm = float(math.hypot(float(w[0]), float(w[1])))
    if p_norm > 1e-5:
        w[0] /= p_norm
        w[1] /= p_norm
    amp = float(min(0.95, 0.38 + 0.03 * len(clean)))
    return np.clip(w, -1.0, 1.0), amp


class AttractorMirror:
    """Observes emergent wave attractors AND relational permeability shifts across encounters.

    Measures:
      - **Polar Attractor Points:** ``(amp * cos(phi), amp * sin(phi))`` colored by subsequent motion.
      - **Emergent Mutual Information** ``I(PhaseBin; MotionSector)`` in bits.
      - **Effective Clusters** ``K_eff = 2^H(phase_bins)`` (8.0 = uniform babble; lower = sharp attractors).
      - **Echo / Phase Coherence:** cosine similarity between Peer X's wave and Peer Y's subsequent wave.
      - **Relational Permeability Timeline:** per-seat rolling history of ``(g_peer0, g_peer1, g_field)``
        revealing how each self opens or shields across lived interactions.
    """

    def __init__(self, window: int = 200, n_bins: int = 8) -> None:
        self.n_bins = int(n_bins)
        self._points: deque[dict[str, Any]] = deque(maxlen=window)
        self._pairs: deque[tuple[int, int]] = deque(maxlen=window)
        self._echo_cos: deque[float] = deque(maxlen=window)
        self._last_wave_by: dict[str, tuple[int, np.ndarray]] = {}
        self._gate_traces: dict[str, deque[list[float]]] = {}

    def reset(self) -> None:
        self._points.clear()
        self._pairs.clear()
        self._echo_cos.clear()
        self._last_wave_by.clear()
        self._gate_traces.clear()

    def _phase_bin(self, w: np.ndarray) -> tuple[float, int]:
        phi = math.atan2(float(w[1]), float(w[0]))
        norm = (phi + math.pi) / (2.0 * math.pi)
        b = int(norm * self.n_bins) % self.n_bins
        return phi, b

    def _motion_sector(self, force: tuple[float, float] | list[float] | np.ndarray) -> int:
        fx, fy = float(force[0]), float(force[1])
        if math.hypot(fx, fy) < 0.15:
            return 0
        ang = math.atan2(fy, fx)
        return 1 + (int(((ang + math.pi) / (2.0 * math.pi)) * 4) % 4)

    def record_gate(self, seat: str, channels: list[float] | np.ndarray) -> None:
        if seat not in self._gate_traces:
            self._gate_traces[seat] = deque(maxlen=60)
        self._gate_traces[seat].append([round(float(v), 3) for v in channels[:3]])

    def record_emission(
        self,
        *,
        tick: int,
        sender: str,
        amp: float,
        wave: np.ndarray | list[float],
        force: tuple[float, float] | list[float] | np.ndarray,
    ) -> None:
        if amp < 0.05:
            return
        w = np.asarray(wave, dtype=np.float32)
        phi, _ = self._phase_bin(w)
        m_sec = self._motion_sector(force)
        self._points.append(
            {
                "sender": sender,
                "x": round(float(amp * math.cos(phi)), 3),
                "y": round(float(amp * math.sin(phi)), 3),
                "phi": round(phi, 3),
                "amp": round(float(amp), 3),
                "sector": m_sec,
            }
        )
        wn = float(np.linalg.norm(w))
        if wn > 1e-5:
            for other, (t_prev, w_prev) in self._last_wave_by.items():
                if other != sender and 0 <= (tick - t_prev) <= 4:
                    on = float(np.linalg.norm(w_prev))
                    if on > 1e-5:
                        self._echo_cos.append(float(np.dot(w, w_prev) / (wn * on)))
        self._last_wave_by[sender] = (tick, w.copy())

    def record_response(
        self,
        *,
        heard_wave: np.ndarray | list[float] | None,
        listener_force: tuple[float, float] | list[float] | np.ndarray,
    ) -> None:
        m_sec = self._motion_sector(listener_force)
        if heard_wave is None:
            self._pairs.append((0, m_sec))
            return
        w = np.asarray(heard_wave, dtype=np.float32)
        if float(np.linalg.norm(w[:2])) < 1e-4:
            self._pairs.append((0, m_sec))
            return
        _, pbin = self._phase_bin(w)
        self._pairs.append((1 + pbin, m_sec))

    def summary(self) -> dict[str, Any]:
        n_pairs = len(self._pairs)
        rows = self.n_bins + 1
        cols = 5
        counts = np.zeros((rows, cols), dtype=np.float64)
        for rb, ms in self._pairs:
            counts[rb, ms] += 1.0

        mi_bits = 0.0
        if n_pairs >= 6:
            p_xy = counts / n_pairs
            p_x = p_xy.sum(axis=1, keepdims=True)
            p_y = p_xy.sum(axis=0, keepdims=True)
            for i in range(rows):
                for j in range(cols):
                    if p_xy[i, j] > 1e-12 and p_x[i, 0] > 1e-12 and p_y[0, j] > 1e-12:
                        mi_bits += float(p_xy[i, j] * math.log2(p_xy[i, j] / (p_x[i, 0] * p_y[0, j])))

        emit_hist = np.zeros(self.n_bins, dtype=np.float64)
        for pt in self._points:
            b = int(((pt["phi"] + math.pi) / (2.0 * math.pi)) * self.n_bins) % self.n_bins
            emit_hist[b] += 1.0
        tot_e = float(emit_hist.sum())
        if tot_e > 0:
            pe = emit_hist / tot_e
            h_bits = -float(sum(p * math.log2(p) for p in pe if p > 1e-12))
            k_eff = float(2.0 ** h_bits)
        else:
            k_eff = float(self.n_bins)

        return {
            "emissions": len(self._points),
            "samples": n_pairs,
            "mutual_info_bits": round(max(0.0, mi_bits), 4),
            "effective_clusters": round(k_eff, 2),
            "echo_coherence": round(float(np.mean(self._echo_cos)), 3) if self._echo_cos else 0.0,
            "points": list(self._points)[-90:],
            "gate_traces": {s: list(q) for s, q in self._gate_traces.items()},
        }
