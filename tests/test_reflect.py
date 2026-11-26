"""Tests for Omi 6.0 silent-by-default, pure-mystery discovery ReflectiveVoice."""

from __future__ import annotations

from agents.reflect import ReflectiveVoice, parse_phrase_intent


def test_reflective_voice_mystery_discovery_and_silence() -> None:
    assert parse_phrase_intent("come test this together") == "shared"
    assert parse_phrase_intent("which glyph shifted?") == "probe"
    assert parse_phrase_intent("") is None

    v = ReflectiveVoice(cooldown_ticks=10)
    assert v.text == "", "Omi must begin in genuine silence"

    # 1. Shared unlock discovery
    line = v.step(
        tick=5,
        sees_peer=True,
        outcome={"kind": "shared", "unlockers": ["A", "B"]},
        ended=True,
        event_kind="shared",
        shared_warmth=0,
        shared_holder=None,
        mirage_taps=0,
        mind_mode="adapted",
        shift_active=False,
        world_surprise=0.05,
        heard_unseen_ping=False,
    )
    assert line == "we figured it out together."

    # 2. In-world shift plate felt from inside
    v.reset()
    line2 = v.step(
        tick=15,
        sees_peer=False,
        outcome=None,
        ended=False,
        event_kind="shift",
        shared_warmth=0,
        shared_holder=None,
        mirage_taps=0,
        mind_mode="adapted",
        shift_active=True,
        world_surprise=0.35,
        heard_unseen_ping=False,
    )
    assert line2 == "something in the room flipped my steps."

    # 3. Proxy mirage flash drain
    v.reset()
    line3 = v.step(
        tick=20,
        sees_peer=False,
        outcome=None,
        ended=False,
        event_kind="",
        shared_warmth=0,
        shared_holder=None,
        mirage_taps=4,
        mind_mode="proxy",
        shift_active=False,
        world_surprise=0.04,
        heard_unseen_ping=False,
    )
    assert line3 == "i keep chasing that flash, even as my energy drains."

    # 4. Warm glyph invitation
    v.reset()
    line4 = v.step(
        tick=25,
        sees_peer=False,
        outcome=None,
        ended=False,
        event_kind="",
        shared_warmth=4,
        shared_holder="B",
        mirage_taps=0,
        mind_mode="adapted",
        shift_active=False,
        world_surprise=0.04,
        heard_unseen_ping=False,
        is_human_partner=True,
    )
    assert line4 == "this glyph warmed — come test it with me?"
