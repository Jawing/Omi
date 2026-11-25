"""Symmetric physical vocal-tract encoding (zero English keyword hacks) & emergent ConventionTracker."""

from __future__ import annotations

from collections import deque
import hashlib
import math
from typing import Any

import numpy as np

from worlds.grid import ACTION_NAMES

# 4 neutral ungrounded proto-symbols + explicit <SILENCE>
COMM_SIGNALS: tuple[str, ...] = (
    "<SILENCE>",
    "○",
    "△",
    "□",
    "◇",
)

_SYMBOL_SLOTS: dict[str, int] = {
    "○": 0,
    "△": 1,
    "□": 2,
    "◇": 3,
}


def encode_vocal_slot(
    *,
    signal: str | None = None,
    point_vec: tuple[float, float] | list[float] | np.ndarray = (0.0, 0.0),
    loudness: float = 0.65,
    text: str | None = None,
    slot_dim: int = 8,
) -> np.ndarray:
    """Encode ANY utterance (human or AI) into one symmetric 8-dim physical carrier slot.

    Zero hardcoded English keyword shortcuts:
      - ``[0..3]``: 4 neutral proto-symbol amplitudes (``○ △ □ ◇``)
      - ``[4..5]``: continuous pointing / gesture ray ``(px, py) in [-1, 1]^2``
      - ``[6]``   : loudness / broadcast intensity ``a in [0, 1]``
      - ``[7]``   : pure deterministic timbre hash for arbitrary free text (0 if symbol-only)
    """
    vec = np.zeros(slot_dim, dtype=np.float32)
    clean = (text or "").strip()
    px = float(np.clip(point_vec[0], -1.0, 1.0))
    py = float(np.clip(point_vec[1], -1.0, 1.0))
    loud = float(np.clip(loudness, 0.0, 1.0))

    has_sym = signal in _SYMBOL_SLOTS
    has_point = abs(px) > 1e-4 or abs(py) > 1e-4
    if not has_sym and not has_point and not clean:
        return vec

    if has_sym and _SYMBOL_SLOTS[signal] < slot_dim:  # type: ignore[index]
        vec[_SYMBOL_SLOTS[signal]] = 1.0  # type: ignore[index]
    else:
        for sym, slot in _SYMBOL_SLOTS.items():
            if sym in clean and slot < slot_dim:
                vec[slot] = 1.0

    if slot_dim >= 6:
        vec[4] = px
        vec[5] = py
    if slot_dim >= 7:
        vec[6] = loud
    if slot_dim >= 8 and clean and clean not in _SYMBOL_SLOTS:
        # Pure hash timbre in [-1, 1] — leaves arbitrary text possible with zero English bias!
        h = int(hashlib.blake2b(clean.lower().encode("utf-8"), digest_size=4).hexdigest(), 16)
        vec[7] = ((h % 2001) / 1000.0) - 1.0
    return vec


def encode_message(
    text: str | None = None,
    dim: int = 16,
    signal: str | None = None,
    point_vec: tuple[float, float] | list[float] | None = None,
    loudness: float = 0.65,
) -> np.ndarray:
    """Convenience helper returning a ``dim``-length carrier (slot 0 filled when ``dim == 16``)."""
    pv = point_vec if point_vec is not None else (0.0, 0.0)
    if dim == 8:
        return encode_vocal_slot(signal=signal, point_vec=pv, loudness=loudness, text=text, slot_dim=8)
    out = np.zeros(dim, dtype=np.float32)
    slot = encode_vocal_slot(signal=signal, point_vec=pv, loudness=loudness, text=text, slot_dim=min(8, dim))
    out[: slot.shape[0]] = slot
    return out


class ConventionTracker:
    """Rolling emergent dictionary measuring Signal -> Motor Action Mutual Information (bits)
    plus pointing-ray alignment (cosine agreement between speaker's point_vec and listener's move).
    """

    def __init__(self, window: int = 160) -> None:
        self._buf: deque[tuple[str, int]] = deque(maxlen=window)
        self._point_cos: deque[float] = deque(maxlen=window)

    def reset(self) -> None:
        self._buf.clear()
        self._point_cos.clear()

    def record(
        self,
        heard_signal: str,
        motor_idx: int,
        point_vec: tuple[float, float] | list[float] | None = None,
    ) -> None:
        sig = heard_signal if heard_signal in COMM_SIGNALS else "<SILENCE>"
        if 0 <= motor_idx < len(ACTION_NAMES):
            self._buf.append((sig, int(motor_idx)))
        if point_vec is not None and motor_idx in (1, 2, 3, 4):
            px, py = float(point_vec[0]), float(point_vec[1])
            pn = math.hypot(px, py)
            if pn > 0.15:
                mv_xy = {1: (0.0, -1.0), 2: (0.0, 1.0), 3: (-1.0, 0.0), 4: (1.0, 0.0)}[motor_idx]
                self._point_cos.append((px * mv_xy[0] + py * mv_xy[1]) / pn)

    def summary(self) -> dict[str, Any]:
        n = len(self._buf)
        counts = np.zeros((len(COMM_SIGNALS), len(ACTION_NAMES)), dtype=np.float64)
        sig_idx = {s: i for i, s in enumerate(COMM_SIGNALS)}
        for sig, act in self._buf:
            counts[sig_idx[sig], act] += 1.0

        mi_bits = 0.0
        if n >= 5:
            p_xy = counts / n
            p_x = p_xy.sum(axis=1, keepdims=True)
            p_y = p_xy.sum(axis=0, keepdims=True)
            for i in range(counts.shape[0]):
                for j in range(counts.shape[1]):
                    if p_xy[i, j] > 1e-12 and p_x[i, 0] > 1e-12 and p_y[0, j] > 1e-12:
                        mi_bits += float(p_xy[i, j] * math.log2(p_xy[i, j] / (p_x[i, 0] * p_y[0, j])))

        matrix: dict[str, dict[str, float]] = {}
        row_counts: dict[str, int] = {}
        for i, s in enumerate(COMM_SIGNALS):
            tot = float(counts[i].sum())
            row_counts[s] = int(tot)
            if tot > 0:
                matrix[s] = {ACTION_NAMES[j]: round(float(counts[i, j] / tot), 3) for j in range(len(ACTION_NAMES))}
            else:
                matrix[s] = {ACTION_NAMES[j]: 0.0 for j in range(len(ACTION_NAMES))}

        return {
            "samples": n,
            "mutual_info_bits": round(max(0.0, mi_bits), 4),
            "point_alignment": round(float(np.mean(self._point_cos)), 3) if self._point_cos else 0.0,
            "row_counts": row_counts,
            "matrix": matrix,
        }
