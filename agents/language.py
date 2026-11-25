"""Ungrounded proto-signal vocabulary, unified acoustic message encoder & emergent ConventionTracker."""

from __future__ import annotations

from collections import deque
import hashlib
import math
import re
from typing import Any

import numpy as np

from worlds.grid import ACTION_NAMES

# 4 neutral, ungrounded proto-signals + explicit <SILENCE> (meaning is earned, never hard-labeled!)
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

_LEXICAL_SLOTS: list[tuple[int, tuple[str, ...]]] = [
    (4, ("north", "up", "top", "↑")),
    (5, ("south", "down", "bottom", "↓")),
    (6, ("west", "left", "←")),
    (7, ("east", "right", "→")),
    (8, ("vault", "coop", "meet", "together", "stag", "join")),
    (9, ("wait", "hold", "sync", "stop", "stay")),
]

_COORD_RE = re.compile(r"\(?\s*(-?\d+(?:\.\d+)?)\s*[, ]\s*(-?\d+(?:\.\d+)?)\s*\)?")


def encode_message(
    text: str | None = None,
    dim: int = 16,
    signal: str | None = None,
    ping_xy: tuple[float, float] | None = None,
) -> np.ndarray:
    """Encode a neutral proto-symbol, spatial ping, or arbitrary free text into a unit vector."""
    vec = np.zeros(dim, dtype=np.float32)
    clean = (text or "").strip()
    if not clean and (signal is None or signal == "<SILENCE>") and ping_xy is None:
        return vec

    # 1. Exact neutral proto-symbol one-hot slots [0..3]
    if signal in _SYMBOL_SLOTS and _SYMBOL_SLOTS[signal] < dim:
        vec[_SYMBOL_SLOTS[signal]] += 1.6
    for sym, slot in _SYMBOL_SLOTS.items():
        if sym in clean and slot < dim:
            vec[slot] += 1.2

    # 2. Optional free-text lexical cues [4..9] + coordinate / ping slot [10..11]
    low = clean.lower()
    for slot, words in _LEXICAL_SLOTS:
        if slot < dim and any(w in low for w in words):
            vec[slot] += 0.9

    if dim >= 12:
        if ping_xy is not None:
            vec[10] = float(np.tanh((ping_xy[0] - 4.0) / 4.0))
            vec[11] = float(np.tanh((ping_xy[1] - 4.0) / 4.0))
        else:
            m = _COORD_RE.search(low)
            if m:
                try:
                    vec[10] = float(np.tanh((float(m.group(1)) - 4.0) / 4.0))
                    vec[11] = float(np.tanh((float(m.group(2)) - 4.0) / 4.0))
                except ValueError:
                    pass

    # 3. Character trigram hash projection into remaining slots [12..dim-1]
    if dim > 12 and low:
        padded = f"^{low}$"
        span = dim - 12
        for i in range(max(1, len(padded) - 2)):
            gram = padded[i : i + 3]
            h = int(hashlib.blake2b(gram.encode("utf-8"), digest_size=4).hexdigest(), 16)
            slot = 12 + (h % span)
            sign = 1.0 if ((h >> 8) & 1) else -1.0
            vec[slot] += sign * 0.45

    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


class ConventionTracker:
    """Rolling emergent dictionary measuring Signal -> Motor Action Mutual Information (bits).

    Tracks how each heard signal (``<SILENCE>``, ``○``, ``△``, ``□``, ``◇``) shifts the
    listener's empirical motor distribution — making emergent conventions directly visible!
    """

    def __init__(self, window: int = 160) -> None:
        self._buf: deque[tuple[str, int]] = deque(maxlen=window)

    def reset(self) -> None:
        self._buf.clear()

    def record(self, heard_signal: str, motor_idx: int) -> None:
        sig = heard_signal if heard_signal in COMM_SIGNALS else "<SILENCE>"
        if 0 <= motor_idx < len(ACTION_NAMES):
            self._buf.append((sig, int(motor_idx)))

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
            "row_counts": row_counts,
            "matrix": matrix,
        }
