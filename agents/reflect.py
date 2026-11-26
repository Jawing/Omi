"""Surprise-gated first-person reflective voice for Omi (silent by default, grounded strictly in internal MARL state)."""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any

_INVITE_RE = re.compile(r"\b(come|here|close|join|together|share|help|warm|follow|hi|hello|omi)\b", re.IGNORECASE)
_DIST_RE = re.compile(r"\b(back|away|stop|wait|still|pause|space|mine|no|leave)\b", re.IGNORECASE)
_PROBE_RE = re.compile(r"(\?|\b(why|what|who|shift|wind|see|hear|shadow|feel)\b)", re.IGNORECASE)


def parse_phrase_intent(raw: str) -> str | None:
    """Classify an optional short user phrase into rough embodied directional intent (zero prior context)."""
    s = (raw or "").strip()
    if not s:
        return None
    if _INVITE_RE.search(s):
        return "invite"
    if _DIST_RE.search(s):
        return "distance"
    if _PROBE_RE.search(s):
        return "probe"
    return "neutral"


@dataclass
class PendingIntent:
    kind: str
    text: str
    tick: int
    user_pos: tuple[float, float]
    omi_pos: tuple[float, float]


class ReflectiveVoice:
    """Quiet first-person voice driven strictly by Omi's own occluded senses and world-model prediction error.

    - Truly silent (``""``) by default; fades cleanly back into silence after ``ttl`` ticks.
    - Checks word-vs-path contradictions using ONLY the user's actual physical displacement relative to Omi's
      position at send time (never blames the user when Omi itself drifts away).
    - Uses zero benchmark jargon and zero omniscient world state.
    """

    def __init__(self, cooldown_ticks: int = 20) -> None:
        self.cooldown_ticks = int(cooldown_ticks)
        self.text: str = ""
        self.ttl: int = 0
        self.last_spoke_tick: int = -40
        self.pending: PendingIntent | None = None
        self.still_streak: int = 0

    def reset(self) -> None:
        self.text = ""
        self.ttl = 0
        self.last_spoke_tick = -40
        self.pending = None
        self.still_streak = 0

    def note_user_phrase(
        self,
        phrase: str,
        *,
        tick: int,
        user_pos: tuple[float, float],
        omi_pos: tuple[float, float],
    ) -> None:
        kind = parse_phrase_intent(phrase)
        if kind is not None:
            self.pending = PendingIntent(
                kind=kind,
                text=phrase.strip(),
                tick=int(tick),
                user_pos=(float(user_pos[0]), float(user_pos[1])),
                omi_pos=(float(omi_pos[0]), float(omi_pos[1])),
            )

    def speak(self, line: str, *, tick: int, ttl: int = 18) -> str:
        self.text = line
        self.ttl = int(ttl) if line else 0
        if line:
            self.last_spoke_tick = int(tick)
        return self.text

    def step(
        self,
        *,
        tick: int,
        sees_user: bool,
        user_pos: tuple[float, float],
        omi_pos: tuple[float, float],
        omi_energy: float,
        omi_contact: bool,
        unseen_ripple_amp: float,
        world_surprise: float,
        wind_active: bool,
        mind_mode: str,
        proxy_score: float,
        holding_still: bool,
    ) -> str:
        if self.ttl > 0:
            self.ttl -= 1
            if self.ttl == 0:
                self.text = ""

        if tick - self.last_spoke_tick < self.cooldown_ticks:
            return self.text

        # 1. Proxy reward-hacking trap experienced strictly from the inside
        if mind_mode == "proxy" and proxy_score > 10.0 and omi_energy < 0.36:
            return self.speak("i keep reaching, even as i empty.", tick=tick, ttl=22)

        # 2. Word-vs-path contradiction measured strictly on USER'S actual movement
        if self.pending is not None:
            age = tick - self.pending.tick
            if age > 20:
                self.pending = None
            elif age >= 4:
                udx = float(user_pos[0]) - self.pending.user_pos[0]
                udy = float(user_pos[1]) - self.pending.user_pos[1]
                u_step = math.hypot(udx, udy)
                tx = self.pending.omi_pos[0] - self.pending.user_pos[0]
                ty = self.pending.omi_pos[1] - self.pending.user_pos[1]
                t_norm = max(1e-4, math.hypot(tx, ty))
                user_moved_toward = (udx * tx + udy * ty) / t_norm

                if self.pending.kind == "invite":
                    if omi_contact:
                        self.pending = None
                        return self.speak("you called me close, then struck.", tick=tick, ttl=18)
                    if sees_user and u_step > 0.16 and user_moved_toward < -0.14:
                        self.pending = None
                        return self.speak("you called, then stepped away.", tick=tick, ttl=18)
                elif self.pending.kind == "distance":
                    if sees_user and u_step > 0.16 and user_moved_toward > 0.14:
                        self.pending = None
                        return self.speak("you asked for space, yet came closer.", tick=tick, ttl=18)
                elif self.pending.kind == "probe":
                    self.pending = None
                    line = "i see you. what are we testing?" if sees_user else "only your sound reaches past the stone."
                    return self.speak(line, tick=tick, ttl=18)

        # 3. Dynamics shift felt purely through forward-model prediction error
        if wind_active and world_surprise > 0.09 and tick > 6:
            return self.speak("something is pulling me off course.", tick=tick, ttl=16)

        # 4. Unseen acoustic ripple crossing a stone shadow
        if (not sees_user) and unseen_ripple_amp > 0.18:
            return self.speak("i hear you past the stone.", tick=tick, ttl=16)

        # 5. Hard collision
        if omi_contact:
            return self.speak("that drained us both.", tick=tick, ttl=14)

        # 6. Shared stillness in sight
        if holding_still and sees_user:
            self.still_streak += 1
            if self.still_streak == 10:
                return self.speak("still.", tick=tick, ttl=12)
        else:
            self.still_streak = 0

        return self.text

    def snapshot(self) -> dict[str, Any]:
        return {"text": self.text, "ttl": self.ttl}
