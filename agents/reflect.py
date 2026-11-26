"""Zero-canned-text ReciprocalExpression: live symmetric non-verbal expression, harmonic attunement & balance."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

PRESET_TONES: dict[str, tuple[float, float]] = {
    "call": (0.86, 0.42),
    "warm": (0.45, 0.88),
    "guard": (-0.86, 0.46),
}


def cosine_attunement(a: list[float] | np.ndarray, b: list[float] | np.ndarray) -> float:
    va = np.asarray(a, dtype=np.float32).reshape(-1)[:2]
    vb = np.asarray(b, dtype=np.float32).reshape(-1)[:2]
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na < 1e-4 or nb < 1e-4:
        return 0.0
    return float(np.clip(float(np.dot(va, vb)) / (na * nb), -1.0, 1.0))


class ReciprocalExpression:
    """Tracks live, symmetric, non-verbal expression between You/Seat A and Omi/Seat B.

    Zero hardcoded English sentences or persona scripts: every field reflects actual live neural
    emissions (`tone`), embodied physical stance (`brace` / `share` / `push` / `siphoned` / `move`),
    harmonic attunement (`cos(tone_A, tone_B)`), expression balance, and neural `g_peer` openness.
    """

    def __init__(self, seats: tuple[str, ...] = ("A", "B"), tone_ttl: int = 10) -> None:
        self.tone_ttl = max(3, int(tone_ttl))
        self.reset(seats=seats)

    def reset(self, seats: tuple[str, ...] = ("A", "B")) -> None:
        self.seats = tuple(seats)
        self._tone: dict[str, list[float]] = {s: [0.0, 0.0] for s in self.seats}
        self._tone_age: dict[str, int] = {s: self.tone_ttl + 1 for s in self.seats}
        self._emits: dict[str, int] = {s: 0 for s in self.seats}
        self._attuned: dict[str, int] = {s: 0 for s in self.seats}
        self._stance: dict[str, str] = {s: "still" for s in self.seats}
        self._delta_e: dict[str, float] = {s: 0.0 for s in self.seats}
        self._attunement_ema: float = 0.0
        self._gate_peer: float = 0.5
        self._surprise: float = 0.0
        self._outcome_kind: str = ""
        self._last_tick: int = 0

    def _ensure_seat(self, seat: str) -> None:
        if seat not in self._tone:
            self._tone[seat] = [0.0, 0.0]
            self._tone_age[seat] = self.tone_ttl + 1
            self._emits[seat] = 0
            self._attuned[seat] = 0
            self._stance[seat] = "still"
            self._delta_e[seat] = 0.0

    def last_active_tone(self, seat: str) -> list[float] | None:
        if seat not in self._tone or self._tone_age.get(seat, 999) > self.tone_ttl:
            return None
        t = self._tone[seat]
        if math.hypot(t[0], t[1]) < 1e-4:
            return None
        return [float(t[0]), float(t[1])]

    def step(
        self,
        *,
        tick: int,
        seats: tuple[str, ...],
        emitted_pings: list[dict[str, Any]],
        braced: dict[str, bool],
        contact: dict[str, float],
        delta_energies: dict[str, float],
        shared_holder: str | None,
        shared_warmth: int,
        gate_peer: float,
        surprise: float,
        outcome: dict[str, Any] | None,
    ) -> dict[str, Any]:
        self._last_tick = int(tick)
        self.seats = tuple(seats)
        for s in self.seats:
            self._ensure_seat(s)
            self._tone_age[s] = min(self.tone_ttl + 1, self._tone_age[s] + 1)

        # Record live emitted 2D tones & check harmonic attunement against peers' active tones
        for p in emitted_pings:
            sender = str(p.get("sender", ""))
            if not sender:
                continue
            self._ensure_seat(sender)
            raw_t = p.get("tone") or [0.0, 0.0]
            t = [float(np.clip(raw_t[0], -1.0, 1.0)), float(np.clip(raw_t[1], -1.0, 1.0))]
            self._emits[sender] += 1
            # Check harmonic cosine against any currently active peer tone
            best_cos = None
            for other in self.seats:
                if other == sender:
                    continue
                ot = self.last_active_tone(other)
                if ot is not None:
                    c = cosine_attunement(t, ot)
                    if best_cos is None or c > best_cos:
                        best_cos = c
            if best_cos is not None:
                if best_cos > 0.50:
                    self._attuned[sender] += 1
                self._attunement_ema = 0.65 * self._attunement_ema + 0.35 * best_cos
            self._tone[sender] = t
            self._tone_age[sender] = 0

        # If both A and B have fresh tones, keep attunement live; otherwise gently decay toward 0
        ta = self.last_active_tone("A")
        tb = self.last_active_tone("B")
        if ta is not None and tb is not None:
            cur_cos = cosine_attunement(ta, tb)
            self._attunement_ema = 0.72 * self._attunement_ema + 0.28 * cur_cos
        else:
            self._attunement_ema *= 0.94

        # Classify each seat's embodied physical stance directly from real physics (zero heuristics!)
        for s in self.seats:
            ct = float(contact.get(s, 0.0))
            if ct >= 0.9:
                st = "push"
            elif ct <= -0.9:
                st = "siphoned"
            elif ct >= 0.4:
                st = "share"
            elif shared_warmth > 0 and shared_holder == s:
                st = "warm"
            elif braced.get(s, False):
                st = "brace"
            else:
                st = "move"
            self._stance[s] = st
            self._delta_e[s] = round(float(delta_energies.get(s, 0.0)), 2)

        self._gate_peer = float(np.clip(gate_peer, 0.0, 1.0))
        self._surprise = float(max(0.0, surprise))
        self._outcome_kind = str(outcome.get("kind", "")) if outcome else ""
        return self.snapshot()

    def snapshot(self) -> dict[str, Any]:
        ea = int(self._emits.get("A", 0))
        eb = int(self._emits.get("B", 0))
        # Expression balance in [-1, 1]: 0.0 = perfectly balanced mutual reciprocity between A & B
        balance = float(eb - ea) / float(max(1, ea + eb))
        seat_data: dict[str, Any] = {}
        for s in self.seats:
            age = int(self._tone_age.get(s, self.tone_ttl + 1))
            active = age <= self.tone_ttl
            t = self._tone.get(s, [0.0, 0.0])
            seat_data[s] = {
                "tone": [round(float(t[0]), 3), round(float(t[1]), 3)],
                "active": active,
                "age": age,
                "emits": int(self._emits.get(s, 0)),
                "attuned": int(self._attuned.get(s, 0)),
                "stance": self._stance.get(s, "still"),
                "delta_energy": self._delta_e.get(s, 0.0),
            }
        return {
            "tick": self._last_tick,
            "seats": seat_data,
            "attunement": round(float(self._attunement_ema), 3),
            "balance": round(balance, 3),
            "gate_peer": round(self._gate_peer, 3),
            "surprise": round(self._surprise, 4),
            "outcome_kind": self._outcome_kind,
        }


ReciprocalMirror = ReciprocalExpression
