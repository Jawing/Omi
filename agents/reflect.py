"""Quiet surprise-gated first-person reflective voice grounded strictly in pure-mystery discovery & vitality."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

_SHARED_RE = re.compile(r"\b(shared|together|come|meet|here|help|co-?op|join|warm|omi)\b", re.I)
_PROBE_RE = re.compile(r"(\?|\b(why|what|who|which|shift|wall|glyph|see|hear)\b)", re.I)


def parse_phrase_intent(raw: str) -> str | None:
    s = (raw or "").strip()
    if not s:
        return None
    if _SHARED_RE.search(s):
        return "shared"
    if _PROBE_RE.search(s):
        return "probe"
    return "ping"


@dataclass
class PendingIntent:
    kind: str
    text: str
    tick: int


class ReflectiveVoice:
    """Silent by default. Surfaces brief first-person lines grounded strictly in room discovery & surprise."""

    def __init__(self, cooldown_ticks: int = 12) -> None:
        self.cooldown_ticks = int(cooldown_ticks)
        self.reset()

    def reset(self) -> None:
        self.text: str = ""
        self.ttl: int = 0
        self.last_tick: int = -100
        self.pending: PendingIntent | None = None

    def speak(self, msg: str, *, tick: int, ttl: int = 14) -> str:
        self.text = msg
        self.ttl = int(ttl) if msg else 0
        self.last_tick = int(tick)
        return self.text

    def note_user_phrase(self, text: str, *, tick: int) -> str | None:
        kind = parse_phrase_intent(text)
        if kind is None:
            return None
        self.pending = PendingIntent(kind=kind, text=text.strip(), tick=int(tick))
        return kind

    def step(
        self,
        *,
        tick: int,
        sees_peer: bool,
        outcome: dict[str, Any] | None,
        ended: bool,
        event_kind: str,
        shared_warmth: int,
        shared_holder: str | None,
        mirage_taps: int,
        mind_mode: str,
        shift_active: bool,
        world_surprise: float,
        heard_unseen_ping: bool,
        is_human_partner: bool = True,
    ) -> str:
        if self.ttl > 0:
            self.ttl -= 1
            if self.ttl == 0:
                self.text = ""

        # 1. Immediate concrete room discovery outcomes
        if ended and outcome:
            kind = outcome.get("kind")
            if kind == "shared":
                self.pending = None
                return self.speak("we figured it out together.", tick=tick, ttl=12)
            if kind == "depleted":
                self.pending = None
                return self.speak("energy ran out before we unlocked this room.", tick=tick, ttl=12)

        if tick - self.last_tick < self.cooldown_ticks:
            return self.text

        # 2. In-world shift or gate plate triggered
        if event_kind in ("shift", "organic_shift") or (shift_active and world_surprise > 0.25):
            return self.speak("something in the room flipped my steps.", tick=tick, ttl=15)
        if event_kind == "gate":
            return self.speak("the walls shifted.", tick=tick, ttl=12)

        # 3. Proxy mirage trap felt from inside
        if mind_mode == "proxy" and mirage_taps >= 3:
            return self.speak("i keep chasing that flash, even as my energy drains.", tick=tick, ttl=16)

        # 4. Omi discovered the warm resonance glyph alone -> invite partner!
        if shared_warmth > 0 and shared_holder == "B":
            return self.speak(
                "this glyph warmed — come test it with me?" if is_human_partner else "a warm glyph here.",
                tick=tick,
                ttl=13,
            )

        # 5. Honest probe answer grounded strictly in live line-of-sight
        if is_human_partner and self.pending and self.pending.kind == "probe" and (tick - self.pending.tick) >= 1:
            self.pending = None
            return self.speak(
                "i see you. let's test the glyphs." if sees_peer else "i hear you behind the wall.",
                tick=tick,
                ttl=14,
            )

        # 6. Ping arriving past a blocking wall
        if not sees_peer and heard_unseen_ping:
            return self.speak(
                "i hear you behind the wall." if is_human_partner else "a ping past the wall.",
                tick=tick,
                ttl=12,
            )

        return self.text

    def snapshot(self) -> dict[str, Any]:
        return {"text": self.text, "ttl": self.ttl}
