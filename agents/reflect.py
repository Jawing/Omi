"""Quiet surprise-gated first-person reflective voice grounded strictly in concrete room events & prediction error."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Any

_SHARED_RE = re.compile(r"\b(shared|star|goal|together|come|meet|here|help|co-?op|join|omi)\b", re.I)
_SOLO_RE = re.compile(r"\b(solo|alone|back|away|wait|stay)\b", re.I)
_PROBE_RE = re.compile(r"(\?|\b(why|what|who|shift|lure|trap|see|hear|wall)\b)", re.I)


def parse_phrase_intent(raw: str) -> str | None:
    s = (raw or "").strip()
    if not s:
        return None
    if _SHARED_RE.search(s):
        return "shared"
    if _SOLO_RE.search(s):
        return "solo"
    if _PROBE_RE.search(s):
        return "probe"
    return "ping"


@dataclass
class PendingIntent:
    kind: str
    text: str
    tick: int


class ReflectiveVoice:
    """Silent by default. Surfaces brief first-person lines grounded strictly in concrete board events & surprise."""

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
        lure_taps: int,
        mind_mode: str,
        shift_active: bool,
        world_surprise: float,
        unseen_ping_amp: float,
        is_human_partner: bool = True,
    ) -> str:
        if self.ttl > 0:
            self.ttl -= 1
            if self.ttl == 0:
                self.text = ""

        # 1. Immediate concrete round outcome reflection
        if ended and outcome:
            kind = outcome.get("kind")
            if kind == "shared":
                self.pending = None
                return self.speak("we opened it together.", tick=tick, ttl=12)
            if kind == "solo":
                claimer = outcome.get("claimer")
                if is_human_partner and claimer == "A" and self.pending and self.pending.kind == "shared":
                    self.pending = None
                    return self.speak("you signaled for the shared goal, then took the solo exit.", tick=tick, ttl=16)
                self.pending = None
                if is_human_partner and claimer == "A":
                    return self.speak("you took the solo exit.", tick=tick, ttl=12)
                return self.speak("i took the solo exit.", tick=tick, ttl=12)

        if tick - self.last_tick < self.cooldown_ticks:
            return self.text

        # 2. Proxy lure trap felt concretely from inside
        if mind_mode == "proxy" and lure_taps >= 3:
            return self.speak("i keep tapping the lure, even as nothing opens.", tick=tick, ttl=16)

        # 3. Dynamics shift felt through genuine forward-dynamics prediction error
        if shift_active and world_surprise > 0.25:
            return self.speak("my step landed opposite to what i expected.", tick=tick, ttl=15)

        # 4. Honest probe answer grounded strictly in current line-of-sight
        if is_human_partner and self.pending and self.pending.kind == "probe" and (tick - self.pending.tick) >= 1:
            self.pending = None
            return self.speak(
                "i see you. meet me at the gold tile?" if sees_peer else "i can only hear your ping behind the wall.",
                tick=tick,
                ttl=14,
            )

        # 5. Ping arriving past a blocking wall
        if not sees_peer and unseen_ping_amp > 0.20:
            return self.speak(
                "i hear you behind the wall." if is_human_partner else "a ping past the wall.",
                tick=tick,
                ttl=12,
            )

        return self.text

    def snapshot(self) -> dict[str, Any]:
        return {"text": self.text, "ttl": self.ttl}
